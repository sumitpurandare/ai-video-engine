"""Unit tests for the motion-planning interface and concrete planners."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from engine.core.exceptions import MotionError
from engine.motion import (
    CameraPose,
    EasingType,
    FlowGuidedMotionPlanner,
    FlowSummary,
    KeyframeMotionPlanner,
    MotionKeyframe,
    MotionPlanner,
    MotionPlanRequest,
    StaticMotionPlanner,
    apply_easing,
)


def _base_request(**overrides: object) -> MotionPlanRequest:
    kwargs: dict[str, object] = {
        "duration_sec": 2.0,
        "fps": 10.0,
        "frame_width": 640,
        "frame_height": 360,
    }
    kwargs.update(overrides)
    return MotionPlanRequest(**kwargs)  # type: ignore[arg-type]


def test_all_planners_conform_to_protocol() -> None:
    for planner in (StaticMotionPlanner(), KeyframeMotionPlanner(), FlowGuidedMotionPlanner()):
        assert isinstance(planner, MotionPlanner)


@pytest.mark.parametrize("easing", list(EasingType))
def test_easing_endpoints_and_monotonicity(easing: EasingType) -> None:
    assert apply_easing(0.0, easing) == pytest.approx(0.0)
    assert apply_easing(1.0, easing) == pytest.approx(1.0)
    values = [apply_easing(step / 10.0, easing) for step in range(11)]
    assert all(b >= a for a, b in zip(values, values[1:]))


def test_static_motion_planner_yields_lazy_neutral_samples() -> None:
    request = _base_request(duration_sec=1.0, fps=5.0)
    plan = StaticMotionPlanner().plan(request)

    samples_iter = plan.iter_samples()
    assert isinstance(samples_iter, Iterator)

    samples = list(samples_iter)
    assert len(samples) == plan.frame_count == 5
    assert samples[0].timestamp_sec == pytest.approx(0.0)
    assert samples[-1].timestamp_sec == pytest.approx(1.0)
    for sample in samples:
        assert sample.pose == CameraPose()


def test_keyframe_motion_planner_interpolation_and_clamping() -> None:
    keyframes = (
        MotionKeyframe(0.5, CameraPose(pan_x=0.0, zoom=1.0), easing=EasingType.LINEAR),
        MotionKeyframe(1.5, CameraPose(pan_x=0.2, zoom=1.2), easing=EasingType.LINEAR),
    )
    plan = KeyframeMotionPlanner().plan(_base_request(keyframes=keyframes))

    # Clamped outside keyframe range.
    assert plan.sample_at(0.0) == CameraPose(pan_x=0.0, zoom=1.0)
    assert plan.sample_at(2.0) == CameraPose(pan_x=0.2, zoom=1.2)

    midpoint = plan.sample_at(1.0)
    assert midpoint.pan_x == pytest.approx(0.1)
    assert midpoint.zoom == pytest.approx(1.1)


def test_keyframe_validation_errors() -> None:
    with pytest.raises(MotionError, match="At least one keyframe"):
        KeyframeMotionPlanner().plan(_base_request(keyframes=()))

    duplicate = (
        MotionKeyframe(0.5, CameraPose()),
        MotionKeyframe(0.5, CameraPose(pan_x=0.1)),
    )
    with pytest.raises(MotionError, match="strictly increasing"):
        KeyframeMotionPlanner().plan(_base_request(keyframes=duplicate))

    past_end = (MotionKeyframe(3.0, CameraPose()),)
    with pytest.raises(MotionError, match="exceeds duration"):
        KeyframeMotionPlanner().plan(_base_request(keyframes=past_end))


def test_flow_guided_planner_zero_and_clamped_motion() -> None:
    zero_summary = FlowSummary(
        mean_magnitude=0.0,
        median_magnitude=0.0,
        max_magnitude=0.0,
        p95_magnitude=0.0,
        mean_dx=0.0,
        mean_dy=0.0,
        dominant_angle_deg=0.0,
        active_pixel_ratio=0.0,
    )
    planner = FlowGuidedMotionPlanner(max_pan=0.05, max_zoom_delta=0.06, pan_gain=1.0)
    plan_zero = planner.plan(_base_request(flow_summary=zero_summary))
    assert plan_zero.sample_at(2.0) == CameraPose()

    strong_summary = FlowSummary(
        mean_magnitude=20.0,
        median_magnitude=18.0,
        max_magnitude=30.0,
        p95_magnitude=28.0,
        mean_dx=80.0,
        mean_dy=-100.0,
        dominant_angle_deg=-51.34,
        active_pixel_ratio=0.95,
    )
    plan_strong = planner.plan(_base_request(flow_summary=strong_summary))
    end_pose = plan_strong.sample_at(2.0)
    assert end_pose.pan_x == pytest.approx(0.05)
    assert end_pose.pan_y == pytest.approx(-0.05)
    assert end_pose.zoom == pytest.approx(1.06)

    with pytest.raises(MotionError, match="requires request.flow_summary"):
        planner.plan(_base_request(flow_summary=None))
