"""Depth map loading, classical heuristic approximation, and optional model adapter.

Important distinction:
- ``ClassicalDepthEstimator`` is a lightweight non-AI heuristic (vertical ground-plane
  prior + local sharpness/contrast + optional center prior). It is **not** a trained
  monocular depth estimation model.
- ``OptionalModelDepthAdapter`` provides a clean hook for future local pretrained models
  (e.g., ONNX Runtime, CoreML, MLX, or PyTorch MPS) without downloading weights or
  importing heavy frameworks automatically.
"""

from __future__ import annotations

import io
from collections.abc import Callable
from typing import BinaryIO

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from engine.core.exceptions import DepthError, ImageLoadError, ImageValidationError
from engine.core.media import (
    ImageSource,
    ImageValidationPolicy,
    _prepare_stream,
    _validate_dimensions,
    validate_image_array,
)
from engine.depth.base import DepthEstimationResult, DepthNormalizationOptions
from engine.depth.normalization import normalize_depth_map

DepthSource = np.ndarray | ImageSource

_NPY_MAGIC = b"\x93NUMPY"
_DEPTH_IMAGE_FORMATS = frozenset({"PNG", "TIFF", "JPEG", "WEBP", "BMP"})


def _read_stream_bytes_bounded(stream: BinaryIO, max_bytes: int) -> bytes:
    payload = stream.read(max_bytes + 1)
    if not payload:
        raise DepthError("Depth map stream is empty.")
    if len(payload) > max_bytes:
        raise DepthError(f"Depth map payload exceeds size limit of {max_bytes:,} bytes.")
    return payload


def _decode_depth_stream(
    stream: BinaryIO,
    *,
    is_npy_hint: bool,
    policy: ImageValidationPolicy,
) -> np.ndarray:
    """Decode a depth stream as ``.npy`` (no pickle) or precision-preserving image."""
    payload = _read_stream_bytes_bounded(stream, policy.max_file_size_bytes)

    if is_npy_hint or payload.startswith(_NPY_MAGIC):
        try:
            array = np.load(io.BytesIO(payload), allow_pickle=False)
        except Exception as exc:
            raise DepthError(f"Failed to load .npy depth map: {exc}") from exc
        if not isinstance(array, np.ndarray):
            raise DepthError("Expected .npy file to contain a single numpy.ndarray.")
        return array

    img: Image.Image | None = None
    try:
        try:
            img = Image.open(io.BytesIO(payload))
        except Image.DecompressionBombError as exc:
            raise DepthError(f"Depth image rejected as decompression bomb: {exc}") from exc
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise DepthError(f"Failed to decode depth map image header: {exc}") from exc

        img_format = img.format.upper() if img.format else None
        if img_format is None or img_format not in _DEPTH_IMAGE_FORMATS:
            raise DepthError(
                f"Unsupported depth image format {img_format!r}. "
                f"Allowed: {sorted(_DEPTH_IMAGE_FORMATS)} or .npy."
            )

        width, height = img.size
        try:
            _validate_dimensions(width, height, policy)
        except ImageValidationError as exc:
            raise DepthError(f"Invalid depth image dimensions: {exc}") from exc

        try:
            img.load()
        except (OSError, ValueError, SyntaxError) as exc:
            raise DepthError(f"Failed to decode depth map pixel data: {exc}") from exc

        # Preserve full precision for 16-bit and float modes; convert color depth maps to L.
        if img.mode in ("I", "I;16", "I;16L", "I;16B", "F", "L"):
            return np.asarray(img, dtype=np.float32)
        return np.asarray(img.convert("L"), dtype=np.float32)
    finally:
        if img is not None:
            img.close()


def load_depth_map(
    source: DepthSource,
    *,
    target_size: tuple[int, int] | None = None,
    options: DepthNormalizationOptions = DepthNormalizationOptions(),
    policy: ImageValidationPolicy = ImageValidationPolicy(),
) -> np.ndarray:
    """Load, validate, normalize to ``float32 [0, 1]``, and optionally resize a depth map.

    Supports in-memory ``np.ndarray``, file paths (``.npy``, PNG, TIFF, JPEG, WEBP, BMP),
    raw ``bytes``, and binary streams.
    """
    if isinstance(source, np.ndarray):
        return normalize_depth_map(source, target_size=target_size, options=options, policy=policy)

    if source is None:
        raise DepthError("Depth map source is missing (None).")

    try:
        stream, should_close, _, source_name = _prepare_stream(source, policy)
    except (ImageLoadError, ImageValidationError) as exc:
        raise DepthError(f"Unable to open depth map source: {exc}") from exc

    is_npy_hint = bool(source_name and str(source_name).lower().endswith(".npy"))
    try:
        raw_depth = _decode_depth_stream(stream, is_npy_hint=is_npy_hint, policy=policy)
    finally:
        if should_close:
            stream.close()

    return normalize_depth_map(raw_depth, target_size=target_size, options=options, policy=policy)


class SuppliedDepthEstimator:
    """Depth estimator backend that wraps an externally supplied depth map."""

    name = "supplied"
    is_learned_model = False

    def __init__(
        self,
        depth_source: DepthSource,
        *,
        normalization: DepthNormalizationOptions = DepthNormalizationOptions(),
        policy: ImageValidationPolicy = ImageValidationPolicy(),
    ) -> None:
        if depth_source is None:
            raise DepthError("SuppliedDepthEstimator requires a non-None depth_source.")
        self._depth_source = depth_source
        self._normalization = normalization
        self._policy = policy

    def estimate(self, image: np.ndarray) -> DepthEstimationResult:
        try:
            validate_image_array(image, policy=self._policy, allowed_channels=(1, 3))
        except ImageValidationError as exc:
            raise DepthError(f"Invalid source image for depth estimation: {exc}") from exc

        height, width = image.shape[:2]
        depth = load_depth_map(
            self._depth_source,
            target_size=(width, height),
            options=self._normalization,
            policy=self._policy,
        )
        return DepthEstimationResult(
            depth=depth,
            source_shape=(int(height), int(width)),
            backend=self.name,
            is_learned_model=self.is_learned_model,
            metadata={"source_type": type(self._depth_source).__name__},
        )


class ClassicalDepthEstimator:
    """Lightweight non-AI depth approximation optimised for Apple M2 (8 GB).

    Combines configurable heuristic cues:
    1. Vertical ground-plane prior (lower pixels assumed closer).
    2. Local texture/sharpness magnitude via Sobel gradients (sharper regions closer).
    3. Gentle radial center prior (optional foreground bias).

    This is strictly a classical approximation for prototyping and testing; it does
    **not** understand 3D semantics like a trained monocular depth model.
    """

    name = "classical_heuristic"
    is_learned_model = False

    def __init__(
        self,
        *,
        vertical_prior_weight: float = 0.55,
        sharpness_weight: float = 0.30,
        center_prior_weight: float = 0.15,
        proxy_scale: float = 0.5,
        smoothing_sigma: float = 2.0,
        invert: bool = False,
        policy: ImageValidationPolicy = ImageValidationPolicy(),
    ) -> None:
        total = vertical_prior_weight + sharpness_weight + center_prior_weight
        if (
            vertical_prior_weight < 0.0
            or sharpness_weight < 0.0
            or center_prior_weight < 0.0
            or total <= 0.0
        ):
            raise DepthError("ClassicalDepthEstimator cue weights must be >= 0 with positive sum.")
        if not (0.1 <= proxy_scale <= 1.0):
            raise DepthError(f"proxy_scale must be in [0.1, 1.0], got {proxy_scale}.")
        if smoothing_sigma < 0.0:
            raise DepthError(f"smoothing_sigma must be >= 0.0, got {smoothing_sigma}.")

        self._w_vertical = vertical_prior_weight / total
        self._w_sharpness = sharpness_weight / total
        self._w_center = center_prior_weight / total
        self._proxy_scale = proxy_scale
        self._smoothing_sigma = smoothing_sigma
        self._invert = invert
        self._policy = policy

    @staticmethod
    def _image_to_gray_uint8(image: np.ndarray) -> np.ndarray:
        if image.dtype == np.float32:
            if float(image.min()) >= 0.0 and float(image.max()) <= 1.0:
                arr = np.clip(image * 255.0, 0.0, 255.0).astype(np.uint8)
            else:
                arr = np.clip(image, 0.0, 255.0).astype(np.uint8)
        else:
            arr = image

        if arr.ndim == 2:
            return arr
        if arr.shape[2] == 1:
            return arr[:, :, 0]
        return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    def estimate(self, image: np.ndarray) -> DepthEstimationResult:
        try:
            validate_image_array(image, policy=self._policy, allowed_channels=(1, 3))
        except ImageValidationError as exc:
            raise DepthError(f"Invalid source image for classical depth estimation: {exc}") from exc

        orig_h, orig_w = image.shape[:2]
        gray = self._image_to_gray_uint8(image)

        work_w = max(16, int(round(orig_w * self._proxy_scale)))
        work_h = max(16, int(round(orig_h * self._proxy_scale)))
        if (work_w, work_h) != (orig_w, orig_h):
            gray_work = cv2.resize(gray, (work_w, work_h), interpolation=cv2.INTER_AREA)
        else:
            gray_work = gray

        combined = np.zeros((work_h, work_w), dtype=np.float32)

        if self._w_vertical > 0.0:
            y_ramp = np.linspace(0.0, 1.0, work_h, dtype=np.float32)[:, None]
            combined += self._w_vertical * y_ramp

        if self._w_sharpness > 0.0:
            grad_x = cv2.Sobel(gray_work, cv2.CV_32F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(gray_work, cv2.CV_32F, 0, 1, ksize=3)
            mag = cv2.magnitude(grad_x, grad_y)
            del grad_x, grad_y
            blur_sigma = max(1.0, min(work_w, work_h) * 0.035)
            sharpness = cv2.GaussianBlur(
                mag,
                (0, 0),
                sigmaX=blur_sigma,
                sigmaY=blur_sigma,
                borderType=cv2.BORDER_REPLICATE,
            )
            del mag
            sharpness_norm = normalize_depth_map(
                sharpness,
                options=DepthNormalizationOptions(
                    clip_percentiles=(2.0, 98.0),
                    constant_fill_value=0.0,
                ),
                policy=self._policy,
            )
            del sharpness
            combined += self._w_sharpness * sharpness_norm
            del sharpness_norm

        if self._w_center > 0.0:
            ys = np.linspace(-1.0, 1.0, work_h, dtype=np.float32)[:, None]
            xs = np.linspace(-1.0, 1.0, work_w, dtype=np.float32)[None, :]
            radial = 1.0 - np.clip(np.sqrt(xs * xs + ys * ys) / np.sqrt(2.0), 0.0, 1.0)
            combined += self._w_center * radial.astype(np.float32, copy=False)

        del gray_work

        if self._smoothing_sigma > 0.0:
            combined = cv2.bilateralFilter(
                combined,
                d=7,
                sigmaColor=0.15,
                sigmaSpace=max(1.0, self._smoothing_sigma * 2.0),
            )

        depth = normalize_depth_map(
            combined,
            target_size=(orig_w, orig_h),
            options=DepthNormalizationOptions(
                invert=self._invert,
                smoothing_sigma=self._smoothing_sigma,
            ),
            policy=self._policy,
        )
        del combined

        return DepthEstimationResult(
            depth=depth,
            source_shape=(int(orig_h), int(orig_w)),
            backend=self.name,
            is_learned_model=self.is_learned_model,
            metadata={
                "proxy_scale": self._proxy_scale,
                "mode": "heuristic_approximation",
            },
        )


class OptionalModelDepthAdapter:
    """Adapter interface for a future local pretrained monocular depth model.

    This adapter never imports ML libraries or downloads weights automatically.
    Callers may inject a local inference callable (e.g., ONNX Runtime, CoreML,
    MLX, or PyTorch MPS) once weights have been installed and license-reviewed.
    """

    is_learned_model = True

    def __init__(
        self,
        *,
        model_name: str = "unconfigured-monocular-depth",
        predictor: Callable[[np.ndarray], np.ndarray] | None = None,
        normalization: DepthNormalizationOptions = DepthNormalizationOptions(),
        policy: ImageValidationPolicy = ImageValidationPolicy(),
    ) -> None:
        if not model_name.strip():
            raise DepthError("model_name must be a non-empty string.")
        self.name = model_name.strip()
        self._predictor = predictor
        self._normalization = normalization
        self._policy = policy

    @property
    def is_available(self) -> bool:
        """Return True only when a local model predictor callable has been configured."""
        return self._predictor is not None

    def estimate(self, image: np.ndarray) -> DepthEstimationResult:
        if self._predictor is None:
            raise DepthError(
                f"Pretrained depth model adapter {self.name!r} is not configured. "
                "Automatic model downloads are disabled; supply a local model predictor "
                "or use ClassicalDepthEstimator / SuppliedDepthEstimator."
            )

        try:
            validate_image_array(image, policy=self._policy, allowed_channels=(1, 3))
        except ImageValidationError as exc:
            raise DepthError(f"Invalid source image for depth model {self.name!r}: {exc}") from exc

        height, width = image.shape[:2]
        raw_prediction = self._predictor(image)
        depth = normalize_depth_map(
            raw_prediction,
            target_size=(width, height),
            options=self._normalization,
            policy=self._policy,
        )
        return DepthEstimationResult(
            depth=depth,
            source_shape=(int(height), int(width)),
            backend=self.name,
            is_learned_model=self.is_learned_model,
            metadata={"mode": "injected_local_model"},
        )
