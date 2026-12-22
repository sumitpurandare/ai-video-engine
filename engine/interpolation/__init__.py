"""Frame interpolation contracts and classical implementations."""

from engine.interpolation.base import FrameInterpolator, interpolate_frames
from engine.interpolation.opencv import OpenCVFrameInterpolator

__all__ = ["FrameInterpolator", "OpenCVFrameInterpolator", "interpolate_frames"]
