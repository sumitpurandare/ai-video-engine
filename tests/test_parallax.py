"""Unit tests for depth-aware 2.5D parallax rendering."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest

from engine.core.exceptions import MotionError
from engine.depth import ClassicalDepthEstimator
from engine.motion import (
    CameraPose,
    EasingType,
    KeyframeMotionPlanner,
    MotionKeyframe,
    MotionPlanRequest,
    OcclusionMode,
    ParallaxConfig,
    generate_parallax_frames,
    parallax_from_image,
    render_parallax_frame,
)


def _make_split_scene(
    height: int = 120,
    width: int = 160,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a synthetic image with a sharp vertical stripe in near FG and far BG."""
    image = np.full((height, width, 3), 20, dtype=np.uint8)
    # Near band (bottom half) has a bright vertical bar at x=80.
    image[height // 2 :, 78:82] = 240
    # Far band (top half) has an identical vertical bar at x=80.
    image[: height // 2, 78:82] = 240

    depth = np.zeros((height, width), dtype=np.float32)
    depth[: height // 2, :] = 0.0  # Far background
    depth[height // 2 :, :] = 1.0  # Near foreground
    return image, depth


def _bar_center_x(frame: np.ndarray, row_slice: slice) -> float:
    band = np.maximum(0.0, frame[row_slice, :, 0].mean(axis=0) - 25.0)
    xs = np.arange(band.shape[0], dtype=np.float64)
    return float(np.sum(xs * band) / np.sum(band))


def test_zero_motion_returns_exact_copy() -> None:
    image, depth = _make_split_scene()
    out = render_parallax_frame(image, depth, CameraPose())
    assert out.shape == image.shape
    assert out.dtype == np.uint8
    assert np.array_equal(out, image)
    assert out is not image


def test_horizontal_pan_separates_foreground_and_background() -> None:
    image, depth = _make_split_scene()
    pose = CameraPose(pan_x=0.05)
    config = ParallaxConfig(
        parallax_strength=1.0,
        pivot_depth=0.5,
        auto_zoom_margin=False,
        depth_smoothing_sigma=0.0,
        occlusion_mode="none",
    )
    out = render_parallax_frame(image, depth, pose, config=config)

    far_center = _bar_center_x(out, slice(10, 40))
    near_center = _bar_center_x(out, slice(80, 110))
    # Foreground shifts further left (lower x) than background under positive pan_x.
    assert near_center < far_center
    assert (far_center - near_center) > 3.0


def test_vertical_pan_and_zoom_transform_image() -> None:
    image, depth = _make_split_scene()
    # Add horizontal bar so vertical displacement is clearly measurable.
    image[28:32, :] = 200
    image[88:92, :] = 200

    config = ParallaxConfig(
        parallax_strength=0.9,
        auto_zoom_margin=False,
        depth_smoothing_sigma=0.0,
        occlusion_mode="none",
    )
    panned = render_parallax_frame(image, depth, CameraPose(pan_y=0.06), config=config)
    assert not np.array_equal(panned, image)

    zoomed = render_parallax_frame(image, depth, CameraPose(zoom=1.12), config=config)
    assert not np.array_equal(zoomed, image)
    assert zoomed.shape == image.shape
    assert zoomed.dtype == np.uint8


def test_intensity_scales_displacement_and_zero_intensity_is_identity() -> None:
    image, depth = _make_split_scene()
    pose = CameraPose(pan_x=0.04)

    zero = render_parallax_frame(
        image,
        depth,
        pose,
        config=ParallaxConfig(intensity=0.0, occlusion_mode="none"),
    )
    assert np.array_equal(zero, image)

    mild = render_parallax_frame(
        image,
        depth,
        pose,
        config=ParallaxConfig(
            intensity=0.5,
            auto_zoom_margin=False,
            depth_smoothing_sigma=0.0,
            occlusion_mode="none",
        ),
    )
    strong = render_parallax_frame(
        image,
        depth,
        pose,
        config=ParallaxConfig(
            intensity=1.5,
            auto_zoom_margin=False,
            depth_smoothing_sigma=0.0,
            occlusion_mode="none",
        ),
    )
    mild_shift = abs(_bar_center_x(mild, slice(80, 110)) - 79.5)
    strong_shift = abs(_bar_center_x(strong, slice(80, 110)) - 79.5)
    assert strong_shift > mild_shift


@pytest.mark.parametrize("occlusion_mode", ["none", "soft_fill", "inpaint"])
def test_occlusion_modes_produce_valid_frames(occlusion_mode: OcclusionMode) -> None:
    image, depth = _make_split_scene()
    out = render_parallax_frame(
        image,
        depth,
        CameraPose(pan_x=0.04),
        config=ParallaxConfig(occlusion_mode=occlusion_mode),
    )
    assert out.shape == image.shape
    assert out.dtype == np.uint8
    assert out.flags["C_CONTIGUOUS"]


def test_generate_parallax_frames_is_lazy_and_respects_max_side() -> None:
    image, depth = _make_split_scene(height=120, width=200)
    request = MotionPlanRequest(
        duration_sec=1.0,
        fps=5.0,
        frame_width=200,
        frame_height=120,
        keyframes=(
            MotionKeyframe(0.0, CameraPose(), easing=EasingType.LINEAR),
            MotionKeyframe(1.0, CameraPose(pan_x=0.04, zoom=1.05), easing=EasingType.LINEAR),
        ),
    )
    plan = KeyframeMotionPlanner().plan(request)

    gen = generate_parallax_frames(
        image,
        depth,
        plan,
        config=ParallaxConfig(max_side=100),
    )
    assert isinstance(gen, Iterator)

    first = next(gen)
    assert first.frame_index == 0
    assert first.frame.shape == (60, 100, 3)
    assert first.frame.dtype == np.uint8

    rest = list(gen)
    assert len(rest) == 4
    assert [item.frame_index for item in rest] == [1, 2, 3, 4]


def test_parallax_from_image_end_to_end_with_bytes() -> None:
    import io

    from PIL import Image

    image, _ = _make_split_scene(height=64, width=96)
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="PNG")

    request = MotionPlanRequest(
        duration_sec=0.5,
        fps=6.0,
        frame_width=96,
        frame_height=64,
        keyframes=(
            MotionKeyframe(0.0, CameraPose()),
            MotionKeyframe(0.5, CameraPose(pan_x=0.03)),
        ),
    )
    plan = KeyframeMotionPlanner().plan(request)
    frames = list(
        parallax_from_image(
            buf.getvalue(),
            plan,
            depth_estimator=ClassicalDepthEstimator(),
        )
    )
    assert len(frames) == plan.frame_count
    assert all(f.frame.shape == (64, 96, 3) for f in frames)


def test_eased_motion_progresses_smoothly_across_frames() -> None:
    image, depth = _make_split_scene(height=120, width=160)
    request = MotionPlanRequest(
        duration_sec=1.0,
        fps=9.0,
        frame_width=160,
        frame_height=120,
        keyframes=(
            MotionKeyframe(0.0, CameraPose(pan_x=0.0), easing=EasingType.EASE_IN_OUT),
            MotionKeyframe(1.0, CameraPose(pan_x=0.06), easing=EasingType.EASE_IN_OUT),
        ),
    )
    plan = KeyframeMotionPlanner().plan(request)
    config = ParallaxConfig(
        parallax_strength=0.8,
        auto_zoom_margin=False,
        depth_smoothing_sigma=0.0,
        occlusion_mode="none",
    )

    centers = [
        _bar_center_x(item.frame, slice(80, 110))
        for item in generate_parallax_frames(image, depth, plan, config=config)
    ]
    assert len(centers) == 9

    # Monotonic leftward shift of the near foreground bar.
    steps = [prev - curr for prev, curr in zip(centers, centers[1:])]
    assert all(step >= 0.0 for step in steps)
    # Ease-in-out moves slower near start/end than around the midpoint.
    mid_step = steps[len(steps) // 2]
    assert mid_step > steps[0]
    assert mid_step > steps[-1]


def test_parallax_validation_errors() -> None:
    image, depth = _make_split_scene()

    with pytest.raises(MotionError, match="does not match"):
        render_parallax_frame(image, depth[:60, :80], CameraPose())

    with pytest.raises(MotionError, match="parallax_strength"):
        ParallaxConfig(parallax_strength=3.0)

    with pytest.raises(MotionError, match="occlusion_mode"):
        ParallaxConfig(occlusion_mode="invalid")  # type: ignore[arg-type]

    with pytest.raises(MotionError, match="Invalid depth map"):
        bad_depth = depth.copy()
        bad_depth[0, 0] = np.nan
        render_parallax_frame(image, bad_depth, CameraPose(pan_x=0.02))
