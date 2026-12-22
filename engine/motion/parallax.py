"""Memory-conscious depth-aware 2.5D parallax animation.

Takes a single RGB (or grayscale) image and a normalized depth map
(``float32``, ``[0.0, 1.0]`` where ``0.0`` = far background and ``1.0`` = near
foreground), then lazily generates frames along a ``MotionPlan`` using
inverse warping (``cv2.remap``) with optional occlusion handling.

Optimised for Apple Silicon M2 (8 GB unified memory):
- Caps working resolution via ``max_side`` (default ``1280``).
- Precomputes coordinate grids and smoothed depth once per sequence.
- Yields ``ParallaxFrame`` objects lazily via a generator without buffering clips.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from engine.core.exceptions import DepthError, ImageValidationError, MotionError
from engine.core.media import (
    ImageLoadOptions,
    ImageSource,
    ImageValidationPolicy,
    load_image,
    validate_image_array,
)
from engine.depth.base import DepthEstimator, DepthNormalizationOptions
from engine.depth.estimator import ClassicalDepthEstimator
from engine.depth.normalization import normalize_depth_map
from engine.motion.planning import CameraPose, MotionPlan

BorderMode = Literal["reflect", "replicate", "constant"]
OcclusionMode = Literal["none", "soft_fill", "inpaint"]

_BORDER_MODE_MAP: dict[BorderMode, int] = {
    "reflect": cv2.BORDER_REFLECT_101,
    "replicate": cv2.BORDER_REPLICATE,
    "constant": cv2.BORDER_CONSTANT,
}


@dataclass(frozen=True, slots=True)
class ParallaxConfig:
    """Configuration controlling depth-aware parallax rendering and memory limits."""

    max_side: int | None = 1280
    parallax_strength: float = 0.8
    pivot_depth: float = 0.5
    intensity: float = 1.0
    max_displacement_fraction: float = 0.08
    depth_smoothing_sigma: float = 1.5
    auto_zoom_margin: bool = True
    border_mode: BorderMode = "reflect"
    occlusion_mode: OcclusionMode = "soft_fill"
    occlusion_gradient_threshold: float = 0.06
    inpaint_radius: int = 3

    def __post_init__(self) -> None:
        if self.max_side is not None and self.max_side < 16:
            raise MotionError(f"max_side must be None or >= 16, got {self.max_side}.")
        if not math.isfinite(self.parallax_strength) or not (0.0 <= self.parallax_strength <= 2.0):
            raise MotionError(
                f"parallax_strength must be in [0.0, 2.0], got {self.parallax_strength}."
            )
        if not math.isfinite(self.pivot_depth) or not (0.0 <= self.pivot_depth <= 1.0):
            raise MotionError(f"pivot_depth must be in [0.0, 1.0], got {self.pivot_depth}.")
        if not math.isfinite(self.intensity) or not (0.0 <= self.intensity <= 2.0):
            raise MotionError(f"intensity must be in [0.0, 2.0], got {self.intensity}.")
        if not (0.0 < self.max_displacement_fraction <= 0.5):
            raise MotionError(
                "max_displacement_fraction must be in (0.0, 0.5], "
                f"got {self.max_displacement_fraction}."
            )
        if self.depth_smoothing_sigma < 0.0:
            raise MotionError(
                f"depth_smoothing_sigma must be >= 0.0, got {self.depth_smoothing_sigma}."
            )
        if self.border_mode not in _BORDER_MODE_MAP:
            raise MotionError(f"Unsupported border_mode: {self.border_mode!r}.")
        if self.occlusion_mode not in ("none", "soft_fill", "inpaint"):
            raise MotionError(f"Unsupported occlusion_mode: {self.occlusion_mode!r}.")
        if not (0.0 < self.occlusion_gradient_threshold <= 1.0):
            raise MotionError(
                "occlusion_gradient_threshold must be in (0.0, 1.0], "
                f"got {self.occlusion_gradient_threshold}."
            )
        if self.inpaint_radius < 1:
            raise MotionError(f"inpaint_radius must be >= 1, got {self.inpaint_radius}.")


@dataclass(frozen=True, slots=True)
class ParallaxFrame:
    """Single lazily generated frame from a parallax animation sequence."""

    frame_index: int
    timestamp_sec: float
    frame: np.ndarray
    pose: CameraPose


@dataclass(frozen=True, slots=True)
class _ParallaxWorkspace:
    """Reusable precomputed buffers shared across frames of one sequence."""

    image: np.ndarray
    depth: np.ndarray
    depth_layer: np.ndarray
    grid_x: np.ndarray
    grid_y: np.ndarray
    edge_mask: np.ndarray | None
    border_code: int


def _normalize_image_uint8(image: np.ndarray) -> np.ndarray:
    try:
        validate_image_array(image, allowed_channels=(1, 3))
    except ImageValidationError as exc:
        raise MotionError(f"Invalid image for parallax rendering: {exc}") from exc

    if image.dtype == np.float32:
        min_val = float(image.min())
        max_val = float(image.max())
        if min_val >= 0.0 and max_val <= 1.0:
            arr = np.clip(image * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            arr = np.clip(image, 0.0, 255.0).astype(np.uint8)
    else:
        arr = image

    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    return np.ascontiguousarray(arr)


def _resize_to_max_side(
    image: np.ndarray,
    depth: np.ndarray,
    max_side: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    if max_side is None:
        return image, depth
    height, width = image.shape[:2]
    longest = max(width, height)
    if longest <= max_side:
        return image, depth

    scale = max_side / longest
    new_w = max(16, int(round(width * scale)))
    new_h = max(16, int(round(height * scale)))
    resized_img = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    resized_depth = cv2.resize(depth, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(resized_img), np.ascontiguousarray(resized_depth, dtype=np.float32)


def _compute_edge_mask(depth: np.ndarray, threshold: float) -> np.ndarray:
    grad_x = cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(grad_x, grad_y)
    del grad_x, grad_y
    binary = (mag >= threshold).astype(np.uint8)
    del mag
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dilated = cv2.dilate(binary, kernel, iterations=1)
    return dilated


def _build_workspace(
    image: np.ndarray,
    depth: np.ndarray,
    config: ParallaxConfig,
) -> _ParallaxWorkspace:
    image_u8 = _normalize_image_uint8(image)
    height, width = image_u8.shape[:2]

    try:
        depth_f32 = normalize_depth_map(
            depth,
            options=DepthNormalizationOptions(smoothing_sigma=config.depth_smoothing_sigma),
        )
    except DepthError as exc:
        raise MotionError(f"Invalid depth map for parallax rendering: {exc}") from exc

    if depth_f32.shape != (height, width):
        raise MotionError(
            f"Depth map shape {depth_f32.shape} does not match image shape {(height, width)}."
        )

    image_u8, depth_f32 = _resize_to_max_side(image_u8, depth_f32, config.max_side)
    work_h, work_w = image_u8.shape[:2]

    # Single coordinate grid allocation reused across all frames.
    xs = np.arange(work_w, dtype=np.float32)
    ys = np.arange(work_h, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(xs, ys)

    depth_layer = np.ascontiguousarray(depth_f32 - config.pivot_depth, dtype=np.float32)
    edge_mask = (
        _compute_edge_mask(depth_f32, config.occlusion_gradient_threshold)
        if config.occlusion_mode != "none"
        else None
    )

    return _ParallaxWorkspace(
        image=image_u8,
        depth=depth_f32,
        depth_layer=depth_layer,
        grid_x=grid_x,
        grid_y=grid_y,
        edge_mask=edge_mask,
        border_code=_BORDER_MODE_MAP[config.border_mode],
    )


def _is_zero_motion(pose: CameraPose, intensity: float) -> bool:
    if intensity <= 1e-8:
        return True
    return (
        abs(pose.pan_x) < 1e-7
        and abs(pose.pan_y) < 1e-7
        and abs(pose.zoom - 1.0) < 1e-7
        and abs(pose.rotation_deg) < 1e-7
    )


def _compute_safe_zoom_margin(
    pose_bounds_pan: float,
    parallax_strength: float,
    pivot_depth: float,
    intensity: float,
) -> float:
    max_depth_factor = 1.0 + max(pivot_depth, 1.0 - pivot_depth) * parallax_strength
    peak_shift_fraction = pose_bounds_pan * intensity * max_depth_factor
    return 1.0 + min(0.25, peak_shift_fraction * 2.0)


def _apply_occlusion_fill(
    warped: np.ndarray,
    edge_mask: np.ndarray,
    depth: np.ndarray,
    config: ParallaxConfig,
) -> np.ndarray:
    if not np.any(edge_mask):
        return warped

    if config.occlusion_mode == "inpaint":
        mask_u8 = edge_mask * 255
        return cv2.inpaint(warped, mask_u8, config.inpaint_radius, cv2.INPAINT_TELEA)

    # Lightweight soft background-biased boundary blend (fast on M2 CPU).
    soft_mask = cv2.GaussianBlur(
        edge_mask.astype(np.float32),
        (0, 0),
        sigmaX=1.5,
        sigmaY=1.5,
        borderType=cv2.BORDER_REPLICATE,
    )
    bg_weight = np.clip(1.0 - depth, 0.05, 1.0)
    weight_num = cv2.GaussianBlur(
        warped.astype(np.float32)
        * (bg_weight[:, :, None] if warped.ndim == 3 else bg_weight),
        (0, 0),
        sigmaX=3.0,
        sigmaY=3.0,
        borderType=cv2.BORDER_REPLICATE,
    )
    weight_den = cv2.GaussianBlur(
        bg_weight,
        (0, 0),
        sigmaX=3.0,
        sigmaY=3.0,
        borderType=cv2.BORDER_REPLICATE,
    )
    den = np.maximum(weight_den, 1e-4)
    bg_fill = weight_num / (den[:, :, None] if warped.ndim == 3 else den)
    alpha = soft_mask[:, :, None] if warped.ndim == 3 else soft_mask
    blended = warped.astype(np.float32) * (1.0 - alpha) + bg_fill * alpha
    return np.ascontiguousarray(np.clip(blended, 0.0, 255.0).astype(np.uint8))


def _render_with_workspace(
    ws: _ParallaxWorkspace,
    pose: CameraPose,
    config: ParallaxConfig,
    *,
    safe_margin_zoom: float = 1.0,
) -> np.ndarray:
    if _is_zero_motion(pose, config.intensity):
        return ws.image.copy()

    height, width = ws.image.shape[:2]
    cx = (width - 1) * 0.5
    cy = (height - 1) * 0.5

    # Per-pixel multiplier: foreground moves further than background relative to pivot_depth.
    depth_mult = 1.0 + ws.depth_layer * config.parallax_strength

    # Inverse-warp centered coordinates with optional rotation.
    dx_centered = ws.grid_x - cx
    dy_centered = ws.grid_y - cy

    angle_rad = math.radians(pose.rotation_deg * config.intensity)
    if abs(angle_rad) > 1e-7:
        cos_a = math.cos(-angle_rad)
        sin_a = math.sin(-angle_rad)
        rot_x = dx_centered * cos_a - dy_centered * sin_a
        rot_y = dx_centered * sin_a + dy_centered * cos_a
        dx_centered, dy_centered = rot_x, rot_y

    zoom_delta = (pose.zoom - 1.0) * config.intensity
    per_pixel_zoom = np.maximum(0.25, (1.0 + zoom_delta * depth_mult) * safe_margin_zoom)

    pan_px_x = pose.pan_x * width * config.intensity
    pan_px_y = pose.pan_y * height * config.intensity

    shift_x = pan_px_x * depth_mult
    shift_y = pan_px_y * depth_mult

    raw_offset_x = (dx_centered / per_pixel_zoom) - (ws.grid_x - cx) + shift_x
    raw_offset_y = (dy_centered / per_pixel_zoom) - (ws.grid_y - cy) + shift_y
    del depth_mult, per_pixel_zoom, dx_centered, dy_centered

    # Hard displacement clamp avoids severe tearing on extreme poses or sharp depth edges.
    max_shift = config.max_displacement_fraction * max(width, height)
    np.clip(raw_offset_x, -max_shift, max_shift, out=raw_offset_x)
    np.clip(raw_offset_y, -max_shift, max_shift, out=raw_offset_y)

    map_x = np.add(ws.grid_x, raw_offset_x, dtype=np.float32)
    map_y = np.add(ws.grid_y, raw_offset_y, dtype=np.float32)
    del raw_offset_x, raw_offset_y

    warped = cv2.remap(
        ws.image,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=ws.border_code,
    )
    del map_x, map_y

    if ws.edge_mask is not None and config.occlusion_mode != "none":
        warped = _apply_occlusion_fill(warped, ws.edge_mask, ws.depth, config)

    return np.ascontiguousarray(warped, dtype=np.uint8)


def render_parallax_frame(
    image: np.ndarray,
    depth: np.ndarray,
    pose: CameraPose,
    *,
    config: ParallaxConfig = ParallaxConfig(),
) -> np.ndarray:
    """Render a single depth-aware parallax frame for the given ``CameraPose``."""
    ws = _build_workspace(image, depth, config)
    margin = (
        _compute_safe_zoom_margin(
            max(abs(pose.pan_x), abs(pose.pan_y)),
            config.parallax_strength,
            config.pivot_depth,
            config.intensity,
        )
        if config.auto_zoom_margin and not _is_zero_motion(pose, config.intensity)
        else 1.0
    )
    return _render_with_workspace(ws, pose, config, safe_margin_zoom=margin)


def generate_parallax_frames(
    image: np.ndarray,
    depth: np.ndarray,
    motion_plan: MotionPlan,
    *,
    config: ParallaxConfig = ParallaxConfig(),
) -> Iterator[ParallaxFrame]:
    """Lazily yield depth-aware parallax frames following ``motion_plan``."""
    ws = _build_workspace(image, depth, config)

    if config.auto_zoom_margin:
        peak_pan = max(
            max(abs(kf.pose.pan_x), abs(kf.pose.pan_y)) for kf in motion_plan.keyframes
        )
        has_motion = any(
            not _is_zero_motion(kf.pose, config.intensity) for kf in motion_plan.keyframes
        )
        safe_margin = (
            _compute_safe_zoom_margin(
                peak_pan,
                config.parallax_strength,
                config.pivot_depth,
                config.intensity,
            )
            if has_motion
            else 1.0
        )
    else:
        safe_margin = 1.0

    for sample in motion_plan.iter_samples():
        rendered = _render_with_workspace(
            ws,
            sample.pose,
            config,
            safe_margin_zoom=safe_margin,
        )
        yield ParallaxFrame(
            frame_index=sample.frame_index,
            timestamp_sec=sample.timestamp_sec,
            frame=rendered,
            pose=sample.pose,
        )


def parallax_from_image(
    image_source: ImageSource,
    motion_plan: MotionPlan,
    *,
    depth_estimator: DepthEstimator | None = None,
    load_options: ImageLoadOptions = ImageLoadOptions(max_side=1280),
    validation_policy: ImageValidationPolicy = ImageValidationPolicy(),
    parallax_config: ParallaxConfig = ParallaxConfig(),
) -> Iterator[ParallaxFrame]:
    """End-to-end lazy helper: load image -> estimate depth -> yield parallax frames."""
    image, _ = load_image(image_source, policy=validation_policy, options=load_options)
    estimator = depth_estimator if depth_estimator is not None else ClassicalDepthEstimator(
        policy=validation_policy,
    )
    depth_result = estimator.estimate(image)
    yield from generate_parallax_frames(
        image,
        depth_result.depth,
        motion_plan,
        config=parallax_config,
    )
