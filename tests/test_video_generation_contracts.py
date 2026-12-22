"""Tests for model-neutral video-generation contracts."""

from pathlib import Path

import numpy as np
import pytest

from engine.video_generation import (
    VideoGenerationRequest,
    VideoGenerationResult,
    VideoGenerator,
)


def test_image_to_video_request_accepts_rgb_image(tmp_path: Path) -> None:
    image = np.zeros((32, 48, 3), dtype=np.uint8)
    request = VideoGenerationRequest(
        task="image-to-video",
        prompt="A gentle camera push-in",
        image=image,
        output_path=tmp_path / "clip.mp4",
    )

    assert request.image is image
    assert request.output_path == tmp_path / "clip.mp4"


def test_text_to_video_request_does_not_need_image(tmp_path: Path) -> None:
    request = VideoGenerationRequest(
        task="text-to-video",
        prompt="A mountain lake at sunrise",
        output_path=tmp_path / "clip.mp4",
    )

    assert request.task == "text-to-video"
    assert request.image is None


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"prompt": " "}, "prompt must not be empty"),
        ({"duration_seconds": 0}, "duration_seconds"),
        ({"fps": 0}, "fps"),
        ({"width": 0}, "width and height"),
        ({"task": "image-to-video"}, "require an image"),
    ],
)
def test_invalid_request_is_rejected(
    tmp_path: Path, overrides: dict[str, object], message: str
) -> None:
    values: dict[str, object] = {
        "task": "text-to-video",
        "prompt": "A moving scene",
        "output_path": tmp_path / "clip.mp4",
    }
    values.update(overrides)

    with pytest.raises(ValueError, match=message):
        VideoGenerationRequest(**values)  # type: ignore[arg-type]


def test_text_to_video_rejects_an_image(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must not include an image"):
        VideoGenerationRequest(
            task="text-to-video",
            prompt="A moving scene",
            image=np.zeros((8, 8, 3), dtype=np.uint8),
            output_path=tmp_path / "clip.mp4",
        )


def test_image_to_video_rejects_non_rgb_or_non_uint8(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="uint8 RGB"):
        VideoGenerationRequest(
            task="image-to-video",
            prompt="Animate this",
            image=np.zeros((8, 8, 3), dtype=np.float32),
            output_path=tmp_path / "clip.mp4",
        )


def test_result_normalizes_path(tmp_path: Path) -> None:
    result = VideoGenerationResult(
        video_path=str(tmp_path / "clip.mp4"),
        backend="test-fake",
        task="image-to-video",
    )

    assert result.video_path == tmp_path / "clip.mp4"


def test_protocol_is_runtime_checkable() -> None:
    class FakeGenerator:
        name = "fake"

        def generate(self, request: VideoGenerationRequest) -> VideoGenerationResult:
            return VideoGenerationResult(
                video_path=request.output_path,
                backend=self.name,
                task=request.task,
            )

    assert isinstance(FakeGenerator(), VideoGenerator)
