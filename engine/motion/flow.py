"""Classical OpenCV optical flow utilities optimised for Apple Silicon M2 (8 GB).

Uses only core ``opencv-python`` backends (DIS and Farneback), operates on
grayscale ``uint8`` inputs internally, supports proxy-scale computation to cut
RAM and CPU cost by ~4x at ``scale=0.5``, and returns ``float32`` flow arrays.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Literal

import cv2
import numpy as np

from engine.core.exceptions import ImageValidationError, MotionError
from engine.core.media import validate_image_array

DisPreset = Literal["ultrafast", "fast", "medium"]

_DIS_PRESET_MAP: dict[DisPreset, int] = {
    "ultrafast": cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST,
    "fast": cv2.DISOPTICAL_FLOW_PRESET_FAST,
    "medium": cv2.DISOPTICAL_FLOW_PRESET_MEDIUM,
}


class FlowBackend(str, Enum):
    """Supported built-in OpenCV dense optical-flow backends."""

    DIS = "dis"
    FARNEBACK = "farneback"


@dataclass(frozen=True, slots=True)
class FlowConfig:
    """Configuration for dense optical-flow estimation."""

    backend: FlowBackend = FlowBackend.DIS
    scale: float = 1.0
    dis_preset: DisPreset = "fast"
    pyr_scale: float = 0.5
    levels: int = 3
    winsize: int = 15
    iterations: int = 3
    poly_n: int = 5
    poly_sigma: float = 1.1
    flags: int = 0
    motion_threshold: float = 0.5

    def __post_init__(self) -> None:
        if not isinstance(self.backend, FlowBackend):
            raise MotionError(f"Unsupported flow backend: {self.backend!r}.")
        if not (0.1 <= self.scale <= 1.0):
            raise MotionError(f"scale must be in [0.1, 1.0], got {self.scale}.")
        if self.dis_preset not in _DIS_PRESET_MAP:
            raise MotionError(f"Unsupported dis_preset: {self.dis_preset!r}.")
        if not (0.0 < self.pyr_scale < 1.0):
            raise MotionError(f"pyr_scale must be in (0, 1), got {self.pyr_scale}.")
        if self.levels < 1:
            raise MotionError(f"levels must be >= 1, got {self.levels}.")
        if self.winsize < 3 or self.winsize % 2 == 0:
            raise MotionError(f"winsize must be an odd integer >= 3, got {self.winsize}.")
        if self.iterations < 1:
            raise MotionError(f"iterations must be >= 1, got {self.iterations}.")
        if self.poly_n not in (5, 7):
            raise MotionError(f"poly_n must be 5 or 7, got {self.poly_n}.")
        if self.poly_sigma <= 0.0:
            raise MotionError(f"poly_sigma must be > 0, got {self.poly_sigma}.")
        if self.motion_threshold < 0.0:
            raise MotionError(f"motion_threshold must be >= 0, got {self.motion_threshold}.")


@dataclass(frozen=True, slots=True)
class FlowSummary:
    """Compact scalar statistics summarizing a dense optical-flow field."""

    mean_magnitude: float
    median_magnitude: float
    max_magnitude: float
    p95_magnitude: float
    mean_dx: float
    mean_dy: float
    dominant_angle_deg: float
    active_pixel_ratio: float


@dataclass(frozen=True, slots=True)
class FlowResult:
    """Dense optical-flow field ``(H, W, 2)`` in ``float32`` plus summary metrics."""

    flow: np.ndarray
    backend: FlowBackend
    scale: float
    source_shape: tuple[int, int]
    summary: FlowSummary


def _to_gray_uint8(frame: np.ndarray) -> np.ndarray:
    """Convert a validated RGB ``(H, W, 3)`` or GRAY ``(H, W)`` frame to uint8 grayscale.

    Expects ``uint8`` in ``[0, 255]`` or normalized ``float32`` in ``[0.0, 1.0]``.
    """
    if frame.dtype == np.float32:
        min_val = float(frame.min())
        max_val = float(frame.max())
        if min_val >= 0.0 and max_val <= 1.0:
            arr = np.clip(frame * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            arr = np.clip(frame, 0.0, 255.0).astype(np.uint8)
    else:
        arr = frame

    if arr.ndim == 2:
        return np.ascontiguousarray(arr)
    if arr.shape[2] == 1:
        return np.ascontiguousarray(arr[:, :, 0])
    return np.ascontiguousarray(cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY))


def _validate_flow_array(flow: np.ndarray) -> np.ndarray:
    if not isinstance(flow, np.ndarray):
        raise MotionError(f"Expected numpy.ndarray flow field, got {type(flow).__name__}.")
    if flow.ndim != 3 or flow.shape[2] != 2:
        raise MotionError(f"Expected flow shape (H, W, 2), got {flow.shape}.")
    if flow.size == 0:
        raise MotionError("Flow field is empty.")
    if not np.all(np.isfinite(flow)):
        raise MotionError("Flow field contains NaN or Inf values.")
    return flow.astype(np.float32, copy=False)


def compute_flow_summary(
    flow: np.ndarray,
    *,
    motion_threshold: float = 0.5,
) -> FlowSummary:
    """Compute lightweight motion statistics from a ``(H, W, 2)`` flow field."""
    if motion_threshold < 0.0:
        raise MotionError(f"motion_threshold must be >= 0, got {motion_threshold}.")

    flow_f32 = _validate_flow_array(flow)
    dx = flow_f32[:, :, 0]
    dy = flow_f32[:, :, 1]
    magnitude = np.hypot(dx, dy)

    mean_dx = float(dx.mean())
    mean_dy = float(dy.mean())
    mean_mag = float(magnitude.mean())
    median_mag = float(np.median(magnitude))
    max_mag = float(magnitude.max())
    p95_mag = float(np.percentile(magnitude, 95))
    active_ratio = float(np.mean(magnitude >= motion_threshold))

    if math.hypot(mean_dx, mean_dy) < 1e-6:
        dominant_angle_deg = 0.0
    else:
        dominant_angle_deg = float(math.degrees(math.atan2(mean_dy, mean_dx)))

    return FlowSummary(
        mean_magnitude=mean_mag,
        median_magnitude=median_mag,
        max_magnitude=max_mag,
        p95_magnitude=p95_mag,
        mean_dx=mean_dx,
        mean_dy=mean_dy,
        dominant_angle_deg=dominant_angle_deg,
        active_pixel_ratio=active_ratio,
    )


def _run_dis(prev_gray: np.ndarray, next_gray: np.ndarray, config: FlowConfig) -> np.ndarray:
    estimator = cv2.DISOpticalFlow_create(_DIS_PRESET_MAP[config.dis_preset])
    return estimator.calc(prev_gray, next_gray, None)


def _run_farneback(
    prev_gray: np.ndarray,
    next_gray: np.ndarray,
    config: FlowConfig,
) -> np.ndarray:
    return cv2.calcOpticalFlowFarneback(
        prev_gray,
        next_gray,
        None,
        config.pyr_scale,
        config.levels,
        config.winsize,
        config.iterations,
        config.poly_n,
        config.poly_sigma,
        config.flags,
    )


def compute_optical_flow(
    prev_frame: np.ndarray,
    next_frame: np.ndarray,
    *,
    config: FlowConfig = FlowConfig(),
) -> FlowResult:
    """Estimate dense optical flow from ``prev_frame`` to ``next_frame``.

    Inputs must share the same spatial dimensions ``(H, W)`` and be ``uint8``
    (``[0, 255]``) or normalized ``float32`` (``[0.0, 1.0]``) in GRAY or RGB layout.
    """
    try:
        validate_image_array(prev_frame, allowed_channels=(1, 3))
        validate_image_array(next_frame, allowed_channels=(1, 3))
    except ImageValidationError as exc:
        raise MotionError(f"Invalid frame for optical flow: {exc}") from exc

    if prev_frame.shape[:2] != next_frame.shape[:2]:
        raise MotionError(
            f"Frame dimensions must match: {prev_frame.shape[:2]} vs {next_frame.shape[:2]}."
        )

    orig_h, orig_w = prev_frame.shape[:2]
    prev_gray = _to_gray_uint8(prev_frame)
    next_gray = _to_gray_uint8(next_frame)

    use_proxy = config.scale < 1.0
    if use_proxy:
        work_w = max(16, int(round(orig_w * config.scale)))
        work_h = max(16, int(round(orig_h * config.scale)))
        if (work_w, work_h) != (orig_w, orig_h):
            prev_work = cv2.resize(prev_gray, (work_w, work_h), interpolation=cv2.INTER_AREA)
            next_work = cv2.resize(next_gray, (work_w, work_h), interpolation=cv2.INTER_AREA)
            # Release full-res gray intermediates before running solver on constrained RAM.
            del prev_gray, next_gray
        else:
            prev_work, next_work = prev_gray, next_gray
            use_proxy = False
    else:
        prev_work, next_work = prev_gray, next_gray
        work_w, work_h = orig_w, orig_h

    if config.backend == FlowBackend.DIS:
        flow = _run_dis(prev_work, next_work, config)
    else:
        flow = _run_farneback(prev_work, next_work, config)

    del prev_work, next_work

    flow = np.asarray(flow, dtype=np.float32)
    if use_proxy and (work_w, work_h) != (orig_w, orig_h):
        scale_x = work_w / orig_w
        scale_y = work_h / orig_h
        flow = cv2.resize(flow, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        flow[:, :, 0] /= scale_x
        flow[:, :, 1] /= scale_y

    flow = np.ascontiguousarray(flow, dtype=np.float32)
    summary = compute_flow_summary(flow, motion_threshold=config.motion_threshold)
    return FlowResult(
        flow=flow,
        backend=config.backend,
        scale=config.scale,
        source_shape=(int(orig_h), int(orig_w)),
        summary=summary,
    )


def flow_to_rgb(
    flow: np.ndarray,
    *,
    max_magnitude: float | None = None,
) -> np.ndarray:
    """Visualize a ``(H, W, 2)`` flow field as a ``uint8`` RGB image using HSV encoding."""
    flow_f32 = _validate_flow_array(flow)
    dx = flow_f32[:, :, 0]
    dy = flow_f32[:, :, 1]

    magnitude, angle_rad = cv2.cartToPolar(dx, dy, angleInDegrees=False)

    if max_magnitude is not None:
        if max_magnitude <= 0.0:
            raise MotionError(f"max_magnitude must be > 0, got {max_magnitude}.")
        norm_ceiling = max_magnitude
    else:
        norm_ceiling = float(magnitude.max())

    hsv = np.empty((flow_f32.shape[0], flow_f32.shape[1], 3), dtype=np.uint8)
    hsv[:, :, 0] = np.mod(angle_rad * (90.0 / math.pi), 180.0).astype(np.uint8)
    hsv[:, :, 1] = 255
    if norm_ceiling < 1e-6:
        hsv[:, :, 2] = 0
    else:
        hsv[:, :, 2] = np.clip((magnitude / norm_ceiling) * 255.0, 0.0, 255.0).astype(np.uint8)

    return np.ascontiguousarray(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB))
