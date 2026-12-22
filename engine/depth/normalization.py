"""Validation, normalization, and resizing utilities for depth maps."""

from __future__ import annotations

import cv2
import numpy as np

from engine.core.exceptions import DepthError, ImageValidationError
from engine.core.media import ImageValidationPolicy, _validate_dimensions
from engine.depth.base import DepthNormalizationOptions

_SUPPORTED_DTYPES = (np.uint8, np.uint16, np.int32, np.float32, np.float64)


def validate_depth_array(
    depth: np.ndarray,
    *,
    policy: ImageValidationPolicy = ImageValidationPolicy(),
    allow_non_finite: bool = False,
) -> np.ndarray:
    """Validate a depth map array and return a 2D ``(H, W)`` view."""
    if not isinstance(depth, np.ndarray):
        raise DepthError(f"Expected numpy.ndarray depth map, got {type(depth).__name__}.")
    if depth.size == 0:
        raise DepthError("Depth map array is empty.")
    if depth.dtype not in _SUPPORTED_DTYPES:
        raise DepthError(
            f"Unsupported depth dtype {depth.dtype}. "
            f"Expected one of {[dt.__name__ for dt in _SUPPORTED_DTYPES]}."
        )

    if depth.ndim == 2:
        depth_2d = depth
    elif depth.ndim == 3 and depth.shape[2] == 1:
        depth_2d = depth[:, :, 0]
    else:
        raise DepthError(
            f"Expected depth map shape (H, W) or (H, W, 1), got {depth.shape}."
        )

    height, width = depth_2d.shape
    try:
        _validate_dimensions(width, height, policy)
    except ImageValidationError as exc:
        raise DepthError(f"Invalid depth map dimensions: {exc}") from exc

    if not allow_non_finite and np.issubdtype(depth_2d.dtype, np.floating):
        if not np.all(np.isfinite(depth_2d)):
            raise DepthError("Depth map contains NaN or Inf values.")

    return depth_2d


def _replace_non_finite(arr: np.ndarray) -> np.ndarray:
    finite_mask = np.isfinite(arr)
    if np.all(finite_mask):
        return arr
    if not np.any(finite_mask):
        raise DepthError("Depth map contains no finite values to recover from.")
    median_val = float(np.median(arr[finite_mask]))
    cleaned = arr.copy()
    cleaned[~finite_mask] = median_val
    return cleaned


def _smooth_depth(arr: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.0:
        return arr
    return cv2.GaussianBlur(
        arr,
        (0, 0),
        sigmaX=sigma,
        sigmaY=sigma,
        borderType=cv2.BORDER_REPLICATE,
    )


def normalize_depth_map(
    depth: np.ndarray,
    *,
    target_size: tuple[int, int] | None = None,
    options: DepthNormalizationOptions = DepthNormalizationOptions(),
    policy: ImageValidationPolicy = ImageValidationPolicy(),
) -> np.ndarray:
    """Validate, normalize to ``float32 [0.0, 1.0]`` (0=far, 1=near), and optionally resize.

    Args:
        depth: Input 2D ``(H, W)`` or ``(H, W, 1)`` array.
        target_size: Optional ``(width, height)`` target resolution.
        options: Normalization, inversion, invalid-value, and smoothing options.
        policy: Shared dimension/pixel-budget guardrails.
    """
    allow_non_finite = options.invalid_value_strategy == "replace_median"
    depth_2d = validate_depth_array(depth, policy=policy, allow_non_finite=allow_non_finite)

    arr = depth_2d.astype(np.float32, copy=False)
    if allow_non_finite:
        arr = _replace_non_finite(arr)

    if options.clip_percentiles is not None:
        low_pct, high_pct = options.clip_percentiles
        # Stride-subsample large arrays when estimating percentiles to save memory/time on M2.
        sample = arr.ravel()
        if sample.size > 1_000_000:
            step = max(1, sample.size // 250_000)
            sample = sample[::step]
        min_val = float(np.percentile(sample, low_pct))
        max_val = float(np.percentile(sample, high_pct))
    else:
        min_val = float(arr.min())
        max_val = float(arr.max())

    span = max_val - min_val
    if span < 1e-6:
        normalized = np.full(depth_2d.shape, options.constant_fill_value, dtype=np.float32)
    else:
        normalized = np.empty(depth_2d.shape, dtype=np.float32)
        np.subtract(arr, min_val, out=normalized)
        np.divide(normalized, span, out=normalized)
        np.clip(normalized, 0.0, 1.0, out=normalized)

    if options.invert:
        np.subtract(1.0, normalized, out=normalized)

    if target_size is not None:
        target_w, target_h = target_size
        try:
            _validate_dimensions(target_w, target_h, policy)
        except ImageValidationError as exc:
            raise DepthError(f"Invalid target depth size {target_size}: {exc}") from exc
        if (normalized.shape[1], normalized.shape[0]) != (target_w, target_h):
            normalized = cv2.resize(
                normalized,
                (target_w, target_h),
                interpolation=cv2.INTER_LINEAR,
            )
            np.clip(normalized, 0.0, 1.0, out=normalized)

    if options.smoothing_sigma > 0.0:
        normalized = _smooth_depth(normalized, options.smoothing_sigma)
        np.clip(normalized, 0.0, 1.0, out=normalized)

    return np.ascontiguousarray(normalized, dtype=np.float32)
