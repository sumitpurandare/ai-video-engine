"""Streaming FFmpeg video encoding for lazy RGB frame sequences."""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from collections.abc import Iterable
from pathlib import Path

import numpy as np


class VideoRenderError(RuntimeError):
    """Raised when video encoding or frame validation fails."""


class FFmpegVideoRenderer:
    """Encode RGB uint8 frames to H.264 MP4 without buffering the full sequence."""

    def __init__(
        self,
        ffmpeg_path: str = "ffmpeg",
        *,
        encoder: str = "auto",
        preset: str = "medium",
        crf: int = 20,
        pixel_format: str = "yuv420p",
    ) -> None:
        if encoder not in {"auto", "libx264", "h264_videotoolbox"}:
            raise ValueError("encoder must be auto, libx264, or h264_videotoolbox")
        if not 0 <= crf <= 51:
            raise ValueError("crf must be between 0 and 51")
        self.ffmpeg_path = ffmpeg_path
        self.encoder = encoder
        self.preset = preset
        self.crf = crf
        self.pixel_format = pixel_format

    def _available_encoder(self) -> str:
        if self.encoder != "auto":
            return self.encoder
        try:
            result = subprocess.run(
                [self.ffmpeg_path, "-hide_banner", "-encoders"],
                check=True,
                capture_output=True,
                text=True,
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            raise VideoRenderError(f"Unable to inspect FFmpeg encoders: {exc}") from exc
        return "h264_videotoolbox" if "h264_videotoolbox" in result.stdout else "libx264"

    def render(
        self,
        frames: Iterable[np.ndarray],
        output_path: str | Path,
        *,
        fps: float,
        width: int,
        height: int,
    ) -> Path:
        """Stream frames into FFmpeg and return the resulting MP4 path."""
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be a finite positive number")
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive")
        executable = shutil.which(self.ffmpeg_path)
        if executable is None:
            raise VideoRenderError(f"FFmpeg executable not found: {self.ffmpeg_path}")

        destination = Path(output_path)
        if destination.suffix.lower() != ".mp4":
            raise ValueError("output_path must have an .mp4 extension")
        destination.parent.mkdir(parents=True, exist_ok=True)
        encoder = self._available_encoder()
        command = [
            executable, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-video_size", f"{width}x{height}", "-framerate", str(fps),
            "-i", "pipe:0", "-an",
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v", encoder,
        ]
        if encoder == "libx264":
            command.extend(["-preset", self.preset, "-crf", str(self.crf)])
        command.extend(["-pix_fmt", self.pixel_format, "-movflags", "+faststart", str(destination)])

        count = 0
        process = None
        with tempfile.TemporaryFile() as stderr_file:
            try:
                process = subprocess.Popen(
                    command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                    stderr=stderr_file,
                )
                assert process.stdin is not None
                for index, frame in enumerate(frames):
                    if not isinstance(frame, np.ndarray):
                        raise VideoRenderError(f"Frame {index} is not a NumPy array")
                    if frame.dtype != np.uint8 or frame.shape != (height, width, 3):
                        raise VideoRenderError(
                            f"Frame {index} must be uint8 RGB with shape "
                            f"({height}, {width}, 3); got {frame.dtype} {frame.shape}"
                        )
                    process.stdin.write(np.ascontiguousarray(frame).tobytes())
                    count += 1
                process.stdin.close()
                return_code = process.wait()
            except Exception as exc:
                if process is not None and process.poll() is None:
                    process.kill()
                    process.wait()
                if isinstance(exc, VideoRenderError):
                    raise
                raise VideoRenderError(f"FFmpeg streaming failed: {exc}") from exc
            stderr_file.seek(0)
            error_text = stderr_file.read().decode("utf-8", errors="replace").strip()

        if count == 0:
            destination.unlink(missing_ok=True)
            raise VideoRenderError("Cannot render an empty frame sequence")
        if return_code != 0:
            destination.unlink(missing_ok=True)
            raise VideoRenderError(f"FFmpeg exited with code {return_code}: {error_text}")
        if not destination.is_file() or destination.stat().st_size == 0:
            raise VideoRenderError("FFmpeg completed without producing a non-empty MP4")
        return destination
