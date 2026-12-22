"""Contracts for replaceable AI video-generation backends."""

from engine.video_generation.base import (
    VideoGenerationRequest,
    VideoGenerationResult,
    VideoGenerator,
)

__all__ = ["VideoGenerationRequest", "VideoGenerationResult", "VideoGenerator"]
