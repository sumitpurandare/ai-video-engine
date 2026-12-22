"""Tests for lazy 2x frame interpolation."""

import numpy as np
import pytest

from engine.core.exceptions import MotionError
from engine.interpolation import OpenCVFrameInterpolator, interpolate_frames
from engine.motion.flow import FlowConfig


def _frame(value: int, height: int = 32, width: int = 40) -> np.ndarray:
    return np.full((height, width, 3), value, dtype=np.uint8)


def test_interpolate_pair_returns_valid_midpoint() -> None:
    interpolator = OpenCVFrameInterpolator(FlowConfig(scale=0.5))
    midpoint = interpolator.interpolate_pair(_frame(0), _frame(100))
    assert midpoint.shape == (32, 40, 3)
    assert midpoint.dtype == np.uint8
    assert midpoint.min() >= 0
    assert midpoint.max() <= 255


def test_interpolate_pair_rejects_mismatched_shapes() -> None:
    interpolator = OpenCVFrameInterpolator()
    with pytest.raises(MotionError, match="identical shapes"):
        interpolator.interpolate_pair(_frame(0), _frame(1, width=41))


def test_interpolate_pair_rejects_non_uint8() -> None:
    interpolator = OpenCVFrameInterpolator()
    with pytest.raises(MotionError, match="uint8"):
        interpolator.interpolate_pair(_frame(0).astype(np.float32), _frame(1))


def test_lazy_sequence_doubles_rate_and_preserves_original_frames() -> None:
    first, second, third = _frame(10), _frame(90), _frame(180)
    output = list(
        interpolate_frames(
            [first, second, third],
            OpenCVFrameInterpolator(FlowConfig(scale=0.5)),
        )
    )
    assert len(output) == 2 * 3 - 1
    assert np.array_equal(output[0], first)
    assert np.array_equal(output[2], second)
    assert np.array_equal(output[4], third)
    assert output[1].shape == first.shape
    assert output[3].shape == second.shape


def test_empty_input_produces_no_frames() -> None:
    assert list(interpolate_frames([], OpenCVFrameInterpolator())) == []


def test_single_frame_is_returned_unchanged() -> None:
    first = _frame(42)
    output = list(interpolate_frames([first], OpenCVFrameInterpolator()))
    assert len(output) == 1
    assert output[0] is first
