"""Tests for the streaming FFmpeg renderer."""

from pathlib import Path

import numpy as np
import pytest

from engine.rendering.ffmpeg import FFmpegVideoRenderer, VideoRenderError


def test_rejects_invalid_fps() -> None:
    renderer = FFmpegVideoRenderer()
    with pytest.raises(ValueError, match="fps"):
        renderer.render([], "out.mp4", fps=0, width=8, height=8)


def test_rejects_wrong_frame_shape_before_encoding(tmp_path: Path, monkeypatch) -> None:
    renderer = FFmpegVideoRenderer()
    monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/ffmpeg")
    monkeypatch.setattr(renderer, "_available_encoder", lambda: "libx264")

    class FakeStdin:
        def write(self, data: bytes) -> int:
            return len(data)

        def close(self) -> None:
            pass

    class FakeProcess:
        stdin = FakeStdin()

        def __init__(self, *args, **kwargs) -> None:
            self.returncode = None

        def wait(self) -> int:
            self.returncode = 0
            return 0

        def poll(self):
            return self.returncode

        def kill(self) -> None:
            self.returncode = -9

    monkeypatch.setattr("subprocess.Popen", FakeProcess)
    frame = np.zeros((7, 8, 3), dtype=np.uint8)
    with pytest.raises(VideoRenderError, match="Frame 0"):
        renderer.render([frame], tmp_path / "bad.mp4", fps=24, width=8, height=8)


def test_rejects_empty_sequence(tmp_path: Path, monkeypatch) -> None:
    renderer = FFmpegVideoRenderer()
    monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/ffmpeg")
    monkeypatch.setattr(renderer, "_available_encoder", lambda: "libx264")

    class FakeStdin:
        def close(self) -> None:
            pass

    class FakeProcess:
        stdin = FakeStdin()

        def __init__(self, *args, **kwargs) -> None:
            self.returncode = None

        def wait(self) -> int:
            self.returncode = 0
            return 0

        def poll(self):
            return self.returncode

        def kill(self) -> None:
            self.returncode = -9

    monkeypatch.setattr("subprocess.Popen", FakeProcess)
    with pytest.raises(VideoRenderError, match="empty"):
        renderer.render([], tmp_path / "empty.mp4", fps=24, width=8, height=8)
