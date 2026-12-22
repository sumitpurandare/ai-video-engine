"""Classical and heuristic motion-processing components."""

from engine.motion.flow import (
    DisPreset,
    FlowBackend,
    FlowConfig,
    FlowResult,
    FlowSummary,
    compute_flow_summary,
    compute_optical_flow,
    flow_to_rgb,
)
from engine.motion.planning import (
    CameraPose,
    EasingType,
    FlowGuidedMotionPlanner,
    KeyframeMotionPlanner,
    MotionKeyframe,
    MotionPlan,
    MotionPlanner,
    MotionPlanRequest,
    MotionSample,
    StaticMotionPlanner,
    apply_easing,
)

__all__ = [
    "CameraPose",
    "DisPreset",
    "EasingType",
    "FlowBackend",
    "FlowConfig",
    "FlowGuidedMotionPlanner",
    "FlowResult",
    "FlowSummary",
    "KeyframeMotionPlanner",
    "MotionKeyframe",
    "MotionPlan",
    "MotionPlanRequest",
    "MotionPlanner",
    "MotionSample",
    "StaticMotionPlanner",
    "apply_easing",
    "compute_flow_summary",
    "compute_optical_flow",
    "flow_to_rgb",
]
