"""Backend-agnostic motion-planning interface and lightweight planners.

Plans are represented as compact keyframes and sampled lazily via generators so
downstream rendering never allocates full-clip frame or transform buffers.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol, runtime_checkable

from engine.core.exceptions import MotionError
from engine.motion.flow import FlowSummary


class EasingType(str, Enum):
    """Supported interpolation curves between camera keyframes."""

    LINEAR = "linear"
    EASE_IN = "ease_in"
    EASE_OUT = "ease_out"
    EASE_IN_OUT = "ease_in_out"


def apply_easing(t: float, easing: EasingType) -> float:
    """Map normalized progress ``t`` in ``[0, 1]`` using the chosen easing curve."""
    if not (0.0 <= t <= 1.0):
        raise MotionError(f"Easing parameter t must be in [0, 1], got {t}.")
    if easing == EasingType.LINEAR:
        return t
    if easing == EasingType.EASE_IN:
        return t * t
    if easing == EasingType.EASE_OUT:
        return 1.0 - (1.0 - t) * (1.0 - t)
    if easing == EasingType.EASE_IN_OUT:
        return 3.0 * t * t - 2.0 * t * t * t
    raise MotionError(f"Unsupported easing type: {easing!r}.")


@dataclass(frozen=True, slots=True)
class CameraPose:
    """Normalized, resolution-independent 2D/2.5D camera state."""

    pan_x: float = 0.0
    pan_y: float = 0.0
    zoom: float = 1.0
    rotation_deg: float = 0.0
    exposure_bias: float = 0.0

    def __post_init__(self) -> None:
        if not all(
            math.isfinite(v)
            for v in (self.pan_x, self.pan_y, self.zoom, self.rotation_deg, self.exposure_bias)
        ):
            raise MotionError("CameraPose fields must be finite numbers.")
        if self.zoom <= 0.0:
            raise MotionError(f"CameraPose zoom must be > 0, got {self.zoom}.")


def _interpolate_pose(start: CameraPose, end: CameraPose, alpha: float) -> CameraPose:
    return CameraPose(
        pan_x=start.pan_x + (end.pan_x - start.pan_x) * alpha,
        pan_y=start.pan_y + (end.pan_y - start.pan_y) * alpha,
        zoom=start.zoom + (end.zoom - start.zoom) * alpha,
        rotation_deg=start.rotation_deg + (end.rotation_deg - start.rotation_deg) * alpha,
        exposure_bias=start.exposure_bias + (end.exposure_bias - start.exposure_bias) * alpha,
    )


@dataclass(frozen=True, slots=True)
class MotionKeyframe:
    """A timestamped camera pose and easing curve for the outgoing segment."""

    time_sec: float
    pose: CameraPose
    easing: EasingType = EasingType.EASE_IN_OUT

    def __post_init__(self) -> None:
        if not math.isfinite(self.time_sec) or self.time_sec < 0.0:
            raise MotionError(f"Keyframe time_sec must be finite and >= 0, got {self.time_sec}.")
        if not isinstance(self.easing, EasingType):
            raise MotionError(f"Unsupported easing type: {self.easing!r}.")


@dataclass(frozen=True, slots=True)
class MotionPlanRequest:
    """Input contract passed to any ``MotionPlanner`` implementation."""

    duration_sec: float
    fps: float
    frame_width: int
    frame_height: int
    keyframes: tuple[MotionKeyframe, ...] = ()
    flow_summary: FlowSummary | None = None
    intensity: float = 1.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.duration_sec) or self.duration_sec <= 0.0:
            raise MotionError(f"duration_sec must be finite and > 0, got {self.duration_sec}.")
        if not math.isfinite(self.fps) or self.fps <= 0.0:
            raise MotionError(f"fps must be finite and > 0, got {self.fps}.")
        if self.frame_width < 16 or self.frame_height < 16:
            raise MotionError(
                f"Frame dimensions must be >= 16x16, got {self.frame_width}x{self.frame_height}."
            )
        if not math.isfinite(self.intensity) or not (0.0 <= self.intensity <= 2.0):
            raise MotionError(f"intensity must be in [0.0, 2.0], got {self.intensity}.")


@dataclass(frozen=True, slots=True)
class MotionSample:
    """Sampled camera pose for a single output frame."""

    frame_index: int
    timestamp_sec: float
    pose: CameraPose


def _validate_keyframes(keyframes: tuple[MotionKeyframe, ...], duration_sec: float) -> None:
    if not keyframes:
        raise MotionError("At least one keyframe is required.")
    prev_time = -1.0
    for kf in keyframes:
        if kf.time_sec > duration_sec + 1e-9:
            raise MotionError(
                f"Keyframe time {kf.time_sec}s exceeds duration {duration_sec}s."
            )
        if kf.time_sec <= prev_time:
            raise MotionError(
                f"Keyframes must have strictly increasing timestamps; got {kf.time_sec}s "
                f"after {prev_time}s."
            )
        prev_time = kf.time_sec


@dataclass(frozen=True, slots=True)
class MotionPlan:
    """Planned camera trajectory with pure, lazy frame sampling."""

    request: MotionPlanRequest
    keyframes: tuple[MotionKeyframe, ...]
    planner_name: str
    metadata: dict[str, float | str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_keyframes(self.keyframes, self.request.duration_sec)

    @property
    def frame_count(self) -> int:
        """Total number of frames implied by duration and fps."""
        return max(1, int(round(self.request.duration_sec * self.request.fps)))

    def sample_at(self, time_sec: float) -> CameraPose:
        """Return the interpolated camera pose at ``time_sec`` (clamped to endpoints)."""
        if not math.isfinite(time_sec):
            raise MotionError(f"time_sec must be finite, got {time_sec}.")

        if time_sec <= self.keyframes[0].time_sec:
            return self.keyframes[0].pose
        if time_sec >= self.keyframes[-1].time_sec:
            return self.keyframes[-1].pose

        for idx in range(len(self.keyframes) - 1):
            start_kf = self.keyframes[idx]
            end_kf = self.keyframes[idx + 1]
            if start_kf.time_sec <= time_sec <= end_kf.time_sec:
                span = end_kf.time_sec - start_kf.time_sec
                raw_t = 0.0 if span <= 0.0 else (time_sec - start_kf.time_sec) / span
                eased_t = apply_easing(min(1.0, max(0.0, raw_t)), start_kf.easing)
                return _interpolate_pose(start_kf.pose, end_kf.pose, eased_t)

        return self.keyframes[-1].pose

    def iter_samples(self) -> Iterator[MotionSample]:
        """Yield ``MotionSample`` objects lazily without materializing a full list."""
        count = self.frame_count
        if count == 1:
            yield MotionSample(frame_index=0, timestamp_sec=0.0, pose=self.sample_at(0.0))
            return

        duration = self.request.duration_sec
        step = duration / (count - 1)
        for index in range(count):
            timestamp = duration if index == count - 1 else index * step
            yield MotionSample(
                frame_index=index,
                timestamp_sec=timestamp,
                pose=self.sample_at(timestamp),
            )


@runtime_checkable
class MotionPlanner(Protocol):
    """Protocol implemented by all classical, heuristic, or learned motion planners."""

    name: str

    def plan(self, request: MotionPlanRequest) -> MotionPlan:
        """Produce a ``MotionPlan`` from the given request."""
        ...


class StaticMotionPlanner:
    """Baseline planner returning a stationary identity camera pose."""

    name = "static"

    def plan(self, request: MotionPlanRequest) -> MotionPlan:
        neutral = CameraPose()
        return MotionPlan(
            request=request,
            keyframes=(
                MotionKeyframe(time_sec=0.0, pose=neutral, easing=EasingType.LINEAR),
                MotionKeyframe(
                    time_sec=request.duration_sec,
                    pose=neutral,
                    easing=EasingType.LINEAR,
                ),
            ),
            planner_name=self.name,
            metadata={"mode": "identity"},
        )


class KeyframeMotionPlanner:
    """Validates and packages caller-supplied keyframes into an interpolated plan."""

    name = "keyframe"

    def plan(self, request: MotionPlanRequest) -> MotionPlan:
        _validate_keyframes(request.keyframes, request.duration_sec)
        return MotionPlan(
            request=request,
            keyframes=request.keyframes,
            planner_name=self.name,
            metadata={"keyframe_count": float(len(request.keyframes))},
        )


class FlowGuidedMotionPlanner:
    """Heuristic planner deriving a subtle clamped camera drift from optical-flow stats.

    This is a deterministic geometric heuristic, not a learned video-generation model.
    """

    name = "flow_guided"

    def __init__(
        self,
        *,
        max_pan: float = 0.08,
        max_zoom_delta: float = 0.08,
        pan_gain: float = 1.0,
        zoom_gain: float = 0.01,
        easing: EasingType = EasingType.EASE_IN_OUT,
    ) -> None:
        if max_pan < 0.0 or max_zoom_delta < 0.0:
            raise MotionError("max_pan and max_zoom_delta must be >= 0.")
        if pan_gain < 0.0 or zoom_gain < 0.0:
            raise MotionError("pan_gain and zoom_gain must be >= 0.")
        self.max_pan = max_pan
        self.max_zoom_delta = max_zoom_delta
        self.pan_gain = pan_gain
        self.zoom_gain = zoom_gain
        self.easing = easing

    def plan(self, request: MotionPlanRequest) -> MotionPlan:
        if request.flow_summary is None:
            raise MotionError("FlowGuidedMotionPlanner requires request.flow_summary.")

        summary = request.flow_summary
        raw_pan_x = (summary.mean_dx / request.frame_width) * self.pan_gain * request.intensity
        raw_pan_y = (summary.mean_dy / request.frame_height) * self.pan_gain * request.intensity
        raw_zoom_delta = (
            summary.median_magnitude
            * self.zoom_gain
            * request.intensity
            * summary.active_pixel_ratio
        )

        pan_x = max(-self.max_pan, min(self.max_pan, raw_pan_x))
        pan_y = max(-self.max_pan, min(self.max_pan, raw_pan_y))
        zoom_delta = max(0.0, min(self.max_zoom_delta, raw_zoom_delta))

        start_pose = CameraPose()
        end_pose = CameraPose(
            pan_x=pan_x,
            pan_y=pan_y,
            zoom=1.0 + zoom_delta,
        )
        return MotionPlan(
            request=request,
            keyframes=(
                MotionKeyframe(time_sec=0.0, pose=start_pose, easing=self.easing),
                MotionKeyframe(time_sec=request.duration_sec, pose=end_pose, easing=self.easing),
            ),
            planner_name=self.name,
            metadata={
                "mode": "heuristic_flow_drift",
                "source_mean_magnitude": summary.mean_magnitude,
                "source_active_ratio": summary.active_pixel_ratio,
            },
        )
