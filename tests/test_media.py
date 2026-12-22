"""Unit tests for image validation and memory-safe image loading."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from engine.core import (
    ImageLoadError,
    ImageLoadOptions,
    ImageValidationError,
    ImageValidationPolicy,
    inspect_image,
    load_image,
    load_image_pair,
    validate_image_array,
)


def _encode_image(
    width: int = 128,
    height: int = 96,
    *,
    fmt: str = "PNG",
    mode: str = "RGB",
    color: tuple[int, ...] | int = (40, 120, 200),
    exif_orientation: int | None = None,
) -> bytes:
    img = Image.new(mode, (width, height), color)
    buf = io.BytesIO()
    save_kwargs: dict[str, object] = {"format": fmt}
    if exif_orientation is not None and fmt == "JPEG":
        exif = Image.Exif()
        exif[274] = exif_orientation
        save_kwargs["exif"] = exif.tobytes()
    img.save(buf, **save_kwargs)
    return buf.getvalue()


def test_load_image_from_path_bytes_and_stream(tmp_path: Path) -> None:
    payload = _encode_image(160, 90, fmt="PNG")
    path = tmp_path / "sample.png"
    path.write_bytes(payload)

    for source in (path, payload, io.BytesIO(payload)):
        arr, meta = load_image(source, options=ImageLoadOptions(max_side=None))
        assert arr.shape == (90, 160, 3)
        assert arr.dtype == np.uint8
        assert arr.flags["C_CONTIGUOUS"]
        assert meta.width == 160
        assert meta.height == 90
        assert meta.channels == 3
        assert meta.format == "PNG"
        assert meta.estimated_rgb_bytes == 160 * 90 * 3


def test_load_image_normalizes_rgba_and_grayscale_to_rgb() -> None:
    rgba_bytes = _encode_image(64, 48, fmt="PNG", mode="RGBA", color=(255, 0, 0, 128))
    gray_bytes = _encode_image(64, 48, fmt="PNG", mode="L", color=180)

    rgb_from_rgba, meta_rgba = load_image(rgba_bytes)
    rgb_from_gray, meta_gray = load_image(gray_bytes)

    assert rgb_from_rgba.shape == (48, 64, 3)
    assert meta_rgba.mode == "RGB"
    # Semi-transparent red composited over black background.
    assert 120 <= int(rgb_from_rgba[0, 0, 0]) <= 135
    assert int(rgb_from_rgba[0, 0, 1]) == 0

    assert rgb_from_gray.shape == (48, 64, 3)
    assert meta_gray.mode == "RGB"
    assert int(rgb_from_gray[0, 0, 0]) == 180


def test_load_image_gray_mode() -> None:
    payload = _encode_image(64, 48, fmt="PNG", mode="RGB", color=(100, 100, 100))
    arr, meta = load_image(payload, options=ImageLoadOptions(color_mode="GRAY"))
    assert arr.shape == (48, 64)
    assert meta.channels == 1
    assert meta.mode == "L"


def test_load_image_downscales_with_max_side_and_even_dimensions() -> None:
    payload = _encode_image(301, 201, fmt="JPEG")
    arr, meta = load_image(
        payload,
        options=ImageLoadOptions(max_side=150, ensure_even_dimensions=True),
    )
    assert max(meta.width, meta.height) <= 150
    assert meta.width % 2 == 0
    assert meta.height % 2 == 0
    assert arr.shape == (meta.height, meta.width, 3)


def test_load_image_applies_exif_orientation() -> None:
    # Orientation 6 rotates 90 degrees CW, swapping width and height.
    payload = _encode_image(120, 80, fmt="JPEG", exif_orientation=6)
    header_meta = inspect_image(payload)
    assert header_meta.width == 120
    assert header_meta.height == 80
    assert header_meta.exif_orientation == 6

    arr, loaded_meta = load_image(payload, options=ImageLoadOptions(max_side=None))
    assert arr.shape == (120, 80, 3)
    assert loaded_meta.width == 80
    assert loaded_meta.height == 120


def test_inspect_image_rejects_policy_violations() -> None:
    tiny = _encode_image(8, 8, fmt="PNG")
    with pytest.raises(ImageValidationError, match="below minimum"):
        inspect_image(tiny)

    wide = _encode_image(200, 20, fmt="PNG")
    with pytest.raises(ImageValidationError, match="aspect ratio"):
        inspect_image(wide, policy=ImageValidationPolicy(max_aspect_ratio=4.0))

    gif_buf = io.BytesIO()
    Image.new("RGB", (64, 64)).save(gif_buf, format="GIF")
    with pytest.raises(ImageValidationError, match="Unsupported image format"):
        inspect_image(gif_buf.getvalue())

    valid = _encode_image(100, 100, fmt="PNG")
    with pytest.raises(ImageValidationError, match="pixel count"):
        inspect_image(valid, policy=ImageValidationPolicy(max_pixels=5000))

    with pytest.raises(ImageValidationError, match="exceeds limit"):
        inspect_image(valid, policy=ImageValidationPolicy(max_file_size_bytes=16))


def test_load_image_error_handling(tmp_path: Path) -> None:
    with pytest.raises(ImageLoadError, match="does not exist"):
        load_image(tmp_path / "missing.png")

    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"not-a-valid-image")
    with pytest.raises(ImageLoadError, match="Failed to decode image header"):
        load_image(corrupt)

    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")
    with pytest.raises(ImageValidationError, match="empty"):
        load_image(empty)


def test_validate_image_array_checks() -> None:
    good = np.zeros((32, 48, 3), dtype=np.uint8)
    validate_image_array(good)

    with pytest.raises(ImageValidationError, match="dtype"):
        validate_image_array(np.zeros((32, 48, 3), dtype=np.float64))

    bad_float = np.zeros((32, 48, 3), dtype=np.float32)
    bad_float[0, 0, 0] = np.nan
    with pytest.raises(ImageValidationError, match="NaN or Inf"):
        validate_image_array(bad_float)

    with pytest.raises(ImageValidationError, match="channel count"):
        validate_image_array(np.zeros((32, 48, 4), dtype=np.uint8))


def test_load_image_pair_matches_or_rejects_mismatch() -> None:
    img_a = _encode_image(128, 96, fmt="PNG")
    img_b = _encode_image(96, 64, fmt="PNG")

    a, b, meta_a, meta_b = load_image_pair(img_a, img_b, match_size=True)
    assert a.shape == b.shape == (96, 128, 3)
    assert meta_a.width == meta_b.width == 128
    assert meta_a.height == meta_b.height == 96

    with pytest.raises(ImageValidationError, match="do not match"):
        load_image_pair(img_a, img_b, match_size=False)
