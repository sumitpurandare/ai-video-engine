"""Contracts and optional adapters for replaceable AI video-generation backends."""

from engine.video_generation.base import (
    VideoGenerationRequest,
    VideoGenerationResult,
    VideoGenerator,
)
from engine.video_generation.comfyui import ComfyUIError, ComfyUIVideoGenerator

__all__ = [
    "ComfyUIError",
    "ComfyUIVideoGenerator",
    "VideoGenerationRequest",
    "VideoGenerationResult",
    "VideoGenerator",
]
