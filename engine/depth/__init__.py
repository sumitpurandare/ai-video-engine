"""Modular depth estimation, loading, and normalization subsystem."""

from engine.depth.base import (
    DepthEstimationResult,
    DepthEstimator,
    DepthNormalizationOptions,
    InvalidValueStrategy,
)
from engine.depth.estimator import (
    ClassicalDepthEstimator,
    DepthSource,
    OptionalModelDepthAdapter,
    SuppliedDepthEstimator,
    load_depth_map,
)
from engine.depth.normalization import normalize_depth_map, validate_depth_array

__all__ = [
    "ClassicalDepthEstimator",
    "DepthEstimationResult",
    "DepthEstimator",
    "DepthNormalizationOptions",
    "DepthSource",
    "InvalidValueStrategy",
    "OptionalModelDepthAdapter",
    "SuppliedDepthEstimator",
    "load_depth_map",
    "normalize_depth_map",
    "validate_depth_array",
]
