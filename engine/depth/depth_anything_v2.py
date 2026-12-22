"""Optional local Hugging Face Depth Anything V2 Small inference adapter.

The adapter only loads files from a user-provided local directory. It never
downloads model weights automatically and imports PyTorch/Transformers lazily.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image

from engine.core.exceptions import DepthError, ImageValidationError
from engine.core.media import ImageValidationPolicy, validate_image_array
from engine.depth.base import DepthEstimationResult, DepthNormalizationOptions
from engine.depth.normalization import normalize_depth_map

DepthDevice = Literal["auto", "cpu", "mps"]


class DepthAnythingV2Estimator:
    """Run a locally installed Hugging Face Depth Anything V2 checkpoint."""

    name = "depth_anything_v2"
    is_learned_model = True

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: DepthDevice = "auto",
        normalization: DepthNormalizationOptions = DepthNormalizationOptions(),
        policy: ImageValidationPolicy = ImageValidationPolicy(),
    ) -> None:
        if device not in {"auto", "cpu", "mps"}:
            raise DepthError(f"Unsupported depth device: {device!r}.")
        self.model_path = Path(model_path).expanduser()
        self.device = device
        self.normalization = normalization
        self.policy = policy
        self._processor = None
        self._model = None
        self._torch = None
        self._resolved_device: str | None = None

    @property
    def is_available(self) -> bool:
        """Whether the configured local model directory exists."""
        return self.model_path.is_dir()

    def _load_model(self) -> None:
        if self._model is not None:
            return
        if not self.is_available:
            raise DepthError(
                f"Depth Anything V2 model directory does not exist: {self.model_path}. "
                "Download the checkpoint separately; automatic downloads are disabled."
            )
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        except ImportError as exc:
            raise DepthError(
                "Depth Anything V2 requires the optional 'depth-ai' dependencies. "
                "Install with: pip install -e '.[depth-ai]'"
            ) from exc

        if self.device == "mps":
            if not torch.backends.mps.is_available():
                raise DepthError("MPS was requested but is not available in this PyTorch build.")
            resolved_device = "mps"
        elif self.device == "cpu":
            resolved_device = "cpu"
        else:
            resolved_device = "mps" if torch.backends.mps.is_available() else "cpu"

        try:
            processor = AutoImageProcessor.from_pretrained(
                str(self.model_path), local_files_only=True
            )
            model = AutoModelForDepthEstimation.from_pretrained(
                str(self.model_path), local_files_only=True
            )
            model.to(resolved_device)
            model.eval()
        except Exception as exc:
            raise DepthError(
                f"Unable to load local Depth Anything V2 checkpoint at {self.model_path}: {exc}"
            ) from exc

        self._torch = torch
        self._processor = processor
        self._model = model
        self._resolved_device = resolved_device

    def estimate(self, image: np.ndarray) -> DepthEstimationResult:
        try:
            validate_image_array(image, policy=self.policy, allowed_channels=(1, 3))
        except ImageValidationError as exc:
            raise DepthError(f"Invalid source image for Depth Anything V2: {exc}") from exc

        self._load_model()
        assert self._torch is not None
        assert self._processor is not None
        assert self._model is not None
        assert self._resolved_device is not None

        height, width = image.shape[:2]
        rgb = image
        if rgb.ndim == 2:
            rgb = np.repeat(rgb[:, :, None], 3, axis=2)
        elif rgb.shape[2] == 1:
            rgb = np.repeat(rgb, 3, axis=2)
        if rgb.dtype != np.uint8:
            if np.issubdtype(rgb.dtype, np.floating):
                scale = 255.0 if float(np.nanmax(rgb)) <= 1.0 else 1.0
                rgb = np.clip(rgb * scale, 0, 255).astype(np.uint8)
            else:
                rgb = np.clip(rgb, 0, 255).astype(np.uint8)

        pil_image = Image.fromarray(np.ascontiguousarray(rgb), mode="RGB")
        try:
            inputs = self._processor(images=pil_image, return_tensors="pt")
            inputs = {key: value.to(self._resolved_device) for key, value in inputs.items()}
            with self._torch.inference_mode():
                outputs = self._model(**inputs)
                prediction = self._torch.nn.functional.interpolate(
                    outputs.predicted_depth.unsqueeze(1),
                    size=(height, width),
                    mode="bicubic",
                    align_corners=False,
                ).squeeze(1)
            raw_depth = prediction[0].detach().float().cpu().numpy()
        except Exception as exc:
            raise DepthError(f"Depth Anything V2 inference failed: {exc}") from exc
        finally:
            pil_image.close()

        depth = normalize_depth_map(
            raw_depth,
            target_size=(width, height),
            options=self.normalization,
            policy=self.policy,
        )
        return DepthEstimationResult(
            depth=depth,
            source_shape=(int(height), int(width)),
            backend=self.name,
            is_learned_model=True,
            metadata={"device": self._resolved_device, "model_path": str(self.model_path)},
        )
