"""Model-neutral contracts for image-to-video and text-to-video adapters.

The contracts deliberately do not implement inference or make assumptions about a
provider's HTTP API. Concrete adapters own authentication, upload, job polling,
download, retries, and provider-specific parameter mapping.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

import numpy as np

VideoGenerationTask = Literal["image-to-video", "text-to-video"]


@dataclass(frozen=True, slots=True)
class VideoGenerationRequest:
    """Validated input contract shared by all video-generation providers."""

    task: VideoGenerationTask
    output_path: Path
    prompt: str
    image: np.ndarray | None = None
    negative_prompt: str | None = None
    duration_seconds: float = 4.0
    fps: int = 24
    width: int = 768
    height: int = 512
    seed: int | None = None
    metadata: dict[str, str | int | float | bool] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.task not in ("image-to-video", "text-to-video"):
            raise ValueError(f"Unsupported video-generation task: {self.task!r}.")
        if not self.prompt.strip():
            raise ValueError("prompt must not be empty.")
        if self.duration_seconds <= 0:
            raise ValueError("duration_seconds must be greater than zero.")
        if self.fps <= 0:
            raise ValueError("fps must be greater than zero.")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("width and height must be greater than zero.")
        if self.task == "image-to-video" and self.image is None:
            raise ValueError("image-to-video requests require an image.")
        if self.task == "text-to-video" and self.image is not None:
            raise ValueError("text-to-video requests must not include an image.")
        if self.image is not None:
            if not isinstance(self.image, np.ndarray):
                raise TypeError("image must be a numpy.ndarray.")
            if self.image.dtype != np.uint8:
                raise ValueError("image must use uint8 RGB pixels.")
            if self.image.ndim != 3 or self.image.shape[2] != 3:
                raise ValueError("image must have shape (height, width, 3) in RGB order.")
            if self.image.shape[0] <= 0 or self.image.shape[1] <= 0:
                raise ValueError("image dimensions must be non-empty.")
        object.__setattr__(self, "output_path", Path(self.output_path))


@dataclass(frozen=True, slots=True)
class VideoGenerationResult:
    """Local artifact and provider metadata returned by a generation adapter."""

    video_path: Path
    backend: str
    task: VideoGenerationTask
    duration_seconds: float | None = None
    fps: float | None = None
    metadata: dict[str, str | int | float | bool] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.backend.strip():
            raise ValueError("backend must not be empty.")
        object.__setattr__(self, "video_path", Path(self.video_path))


@runtime_checkable
class VideoGenerator(Protocol):
    """Replaceable backend contract for genuine generative video synthesis."""

    name: str

    def generate(self, request: VideoGenerationRequest) -> VideoGenerationResult:
        """Generate a video and return its local artifact location."""
        ...
