"""Typed domain exceptions for the AI Video Engine."""

from __future__ import annotations


class EngineError(Exception):
    """Base exception for all engine errors."""


class ImageLoadError(EngineError):
    """Raised when an image source cannot be opened or decoded."""


class ImageValidationError(EngineError):
    """Raised when an image violates validation or memory-budget constraints."""


class MotionError(EngineError):
    """Raised when optical flow or motion-planning inputs are invalid."""


class DepthError(EngineError):
    """Raised when depth estimation, loading, or normalization fails."""
