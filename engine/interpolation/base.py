"""Contracts and lazy utilities for frame interpolation."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Protocol

import numpy as np


class FrameInterpolator(Protocol):
    """Backend contract for generating an intermediate frame between two RGB frames."""

    def interpolate_pair(self, first: np.ndarray, second: np.ndarray) -> np.ndarray:
        """Return one intermediate RGB frame between two equally sized input frames."""
        ...


def interpolate_frames(
    frames: Iterable[np.ndarray],
    interpolator: FrameInterpolator,
) -> Iterator[np.ndarray]:
    """Lazily turn an input sequence into a 2x-rate sequence.

    The first input frame is emitted unchanged. Each subsequent input contributes
    one interpolated midpoint followed by that original frame. Only two source
    frames are retained at a time.
    """
    iterator = iter(frames)
    try:
        previous = next(iterator)
    except StopIteration:
        return

    yield previous
    for current in iterator:
        yield interpolator.interpolate_pair(previous, current)
        yield current
        previous = current
