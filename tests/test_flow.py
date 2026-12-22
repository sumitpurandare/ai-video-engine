"""Unit tests for classical OpenCV optical flow utilities."""

from __future__ import annotations

import numpy as np
import pytest

from engine.core.exceptions import MotionError
from engine.motion import (
    FlowBackend,
    FlowConfig,
    compute_flow_summary,
    compute_optical_flow,
    flow_to_rgb,
)


def _make_textured_frame(height: int = 128, width: int = 160) -> np.ndarray:
    """Create a deterministic high-texture RGB image well-suited for optical flow."""
    rng = np.random.default_rng(42)
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    pattern = (
        0.4 * np.sin(2.0 * np.pi * x * 6.0) * np.cos(2.0 * np.pi * y * 5.0)
        + 0.3 * np.sin(2.0 * np.pi * (x * 11.0 + y * 7.0))
        + 0.3 * rng.random((height, width), dtype=np.float32)
    )
    gray = np.clip((pattern * 0.5 + 0.5) * 255.0, 0.0, 255.0).astype(np.uint8)
    return np.stack([gray, gray, gray], axis=-1)


def _shift_frame(frame: np.ndarray, dx: int, dy: int) -> np.ndarray:
    return np.roll(np.roll(frame, shift=dy, axis=0), shift=dx, axis=1)


def test_zero_motion_produces_near_zero_flow() -> None:
    frame = _make_textured_frame()
    result = compute_optical_flow(frame, frame, config=FlowConfig(backend=FlowBackend.DIS))

    assert result.flow.shape == (128, 160, 2)
    assert result.flow.dtype == np.float32
    assert result.source_shape == (128, 160)
    assert result.summary.mean_magnitude < 0.2
    assert result.summary.active_pixel_ratio < 0.05


@pytest.mark.parametrize("backend", [FlowBackend.DIS, FlowBackend.FARNEBACK])
def test_horizontal_shift_direction_and_magnitude(backend: FlowBackend) -> None:
    frame_a = _make_textured_frame()
    frame_b = _shift_frame(frame_a, dx=4, dy=0)

    result = compute_optical_flow(
        frame_a,
        frame_b,
        config=FlowConfig(backend=backend, scale=1.0),
    )

    interior = result.flow[16:-16, 16:-16]
    mean_dx = float(interior[:, :, 0].mean())
    mean_dy = float(interior[:, :, 1].mean())
    assert 2.5 <= mean_dx <= 5.5
    assert abs(mean_dy) < 1.0


@pytest.mark.parametrize("backend", [FlowBackend.DIS, FlowBackend.FARNEBACK])
def test_vertical_shift_detection(backend: FlowBackend) -> None:
    frame_a = _make_textured_frame()
    frame_b = _shift_frame(frame_a, dx=0, dy=-3)

    result = compute_optical_flow(frame_a, frame_b, config=FlowConfig(backend=backend))

    interior = result.flow[16:-16, 16:-16]
    mean_dx = float(interior[:, :, 0].mean())
    mean_dy = float(interior[:, :, 1].mean())
    assert abs(mean_dx) < 1.0
    assert -4.5 <= mean_dy <= -1.5


def test_proxy_scale_rescales_flow_vectors_to_source_resolution() -> None:
    frame_a = _make_textured_frame(height=160, width=200)
    frame_b = _shift_frame(frame_a, dx=6, dy=0)

    result = compute_optical_flow(
        frame_a,
        frame_b,
        config=FlowConfig(backend=FlowBackend.FARNEBACK, scale=0.5),
    )

    assert result.flow.shape == (160, 200, 2)
    assert result.scale == 0.5
    interior = result.flow[20:-20, 20:-20]
    assert 4.0 <= float(interior[:, :, 0].mean()) <= 8.0


def test_float32_normalized_frames_supported() -> None:
    frame_a = _make_textured_frame().astype(np.float32) / 255.0
    frame_b = _shift_frame(frame_a, dx=3, dy=0)

    result = compute_optical_flow(frame_a, frame_b, config=FlowConfig(backend=FlowBackend.DIS))
    interior = result.flow[16:-16, 16:-16]
    assert 1.8 <= float(interior[:, :, 0].mean()) <= 4.5


def test_compute_flow_summary_exact_synthetic_field() -> None:
    flow = np.zeros((20, 30, 2), dtype=np.float32)
    flow[:, :, 0] = 3.0
    flow[:, :, 1] = 4.0

    summary = compute_flow_summary(flow, motion_threshold=1.0)
    assert summary.mean_dx == pytest.approx(3.0)
    assert summary.mean_dy == pytest.approx(4.0)
    assert summary.mean_magnitude == pytest.approx(5.0)
    assert summary.median_magnitude == pytest.approx(5.0)
    assert summary.max_magnitude == pytest.approx(5.0)
    assert summary.active_pixel_ratio == pytest.approx(1.0)
    assert summary.dominant_angle_deg == pytest.approx(53.130102, abs=1e-3)


def test_flow_to_rgb_contract_and_zero_flow() -> None:
    zero_flow = np.zeros((32, 48, 2), dtype=np.float32)
    rgb_zero = flow_to_rgb(zero_flow)
    assert rgb_zero.shape == (32, 48, 3)
    assert rgb_zero.dtype == np.uint8
    assert int(rgb_zero.max()) == 0

    moving = np.zeros((32, 48, 2), dtype=np.float32)
    moving[:, :, 0] = 2.5
    rgb_moving = flow_to_rgb(moving, max_magnitude=5.0)
    assert rgb_moving.shape == (32, 48, 3)
    assert int(rgb_moving.max()) > 100


def test_flow_validation_errors() -> None:
    frame_a = np.zeros((64, 64, 3), dtype=np.uint8)
    frame_b = np.zeros((64, 80, 3), dtype=np.uint8)

    with pytest.raises(MotionError, match="dimensions must match"):
        compute_optical_flow(frame_a, frame_b)

    tiny = np.zeros((8, 8, 3), dtype=np.uint8)
    with pytest.raises(MotionError, match="Invalid frame"):
        compute_optical_flow(tiny, tiny)

    with pytest.raises(MotionError, match="scale must be"):
        FlowConfig(scale=0.05)

    with pytest.raises(MotionError, match="winsize must be an odd"):
        FlowConfig(winsize=14)
