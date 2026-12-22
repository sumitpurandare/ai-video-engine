"""Interfaces and shared contracts for depth estimation.

Standard depth convention used throughout the engine:
- dtype: ``numpy.float32`` (contiguous)
- shape: ``(H, W)``
- range: ``[0.0, 1.0]`` where ``0.0`` is far background and ``1.0`` is near foreground.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

import numpy as np

from engine.core.exceptions import DepthError

InvalidValueStrategy = Literal["raise", "replace_median"]


@dataclass(frozen=True, slots=True)
class DepthNormalizationOptions:
    """Options controlling validation, scaling, and cleanup of depth maps."""

    invert: bool = False
    invalid_value_strategy: InvalidValueStrategy = "raise"
    clip_percentiles: tuple[float, float] | None = None
    constant_fill_value: float = 0.5
    smoothing_sigma: float = 0.0

    def __post_init__(self) -> None:
        if self.invalid_value_strategy not in ("raise", "replace_median"):
            raise DepthError(
                f"Unsupported invalid_value_strategy: {self.invalid_value_strategy!r}."
            )
        if self.clip_percentiles is not None:
            low, high = self.clip_percentiles
            if not (0.0 <= low < high <= 100.0):
                raise DepthError(
                    f"clip_percentiles must satisfy 0 <= low < high <= 100, got {(low, high)}."
                )
        if not (0.0 <= self.constant_fill_value <= 1.0):
            raise DepthError(
                f"constant_fill_value must be in [0.0, 1.0], got {self.constant_fill_value}."
            )
        if self.smoothing_sigma < 0.0:
            raise DepthError(f"smoothing_sigma must be >= 0.0, got {self.smoothing_sigma}.")


@dataclass(frozen=True, slots=True)
class DepthEstimationResult:
    """Normalized depth map produced by a ``DepthEstimator`` backend."""

    depth: np.ndarray
    source_shape: tuple[int, int]
    backend: str
    is_learned_model: bool
    metadata: dict[str, float | str] = field(default_factory=dict)


@runtime_checkable
class DepthEstimator(Protocol):
    """Replaceable protocol implemented by all depth-estimation backends."""

    name: str
    is_learned_model: bool

    def estimate(self, image: np.ndarray) -> DepthEstimationResult:
        """Estimate or supply a normalized ``float32`` depth map matching ``image``."""
        ...
