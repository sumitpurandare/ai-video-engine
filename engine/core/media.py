"""Modular, memory-conscious image validation and loading utilities.

Designed for Apple Silicon M2 (8 GB unified memory):
- Validates image headers and pixel budgets before full pixel decode.
- Uses Pillow ``draft()`` when safely downscaling large JPEGs.
- Returns contiguous ``uint8`` RGB (or GRAY) arrays to avoid redundant copies.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Literal

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from engine.core.exceptions import ImageLoadError, ImageValidationError

ImageSource = str | Path | bytes | bytearray | memoryview | BinaryIO
ColorMode = Literal["RGB", "GRAY"]

_EXIF_ORIENTATION_TAG = 274
_SWAP_DIMENSION_ORIENTATIONS = frozenset({5, 6, 7, 8})
_DEFAULT_ALLOWED_FORMATS = frozenset({"JPEG", "PNG", "WEBP", "BMP", "TIFF"})
_RESAMPLING_LANCZOS = Image.Resampling.LANCZOS


@dataclass(frozen=True, slots=True)
class ImageValidationPolicy:
    """Bounds enforced before and after decoding an image."""

    allowed_formats: frozenset[str] = _DEFAULT_ALLOWED_FORMATS
    min_width: int = 16
    min_height: int = 16
    max_width: int = 4096
    max_height: int = 4096
    max_pixels: int = 12_000_000
    max_file_size_bytes: int = 25 * 1024 * 1024
    max_aspect_ratio: float = 8.0

    def __post_init__(self) -> None:
        if self.min_width <= 0 or self.min_height <= 0:
            raise ImageValidationError("Minimum width and height must be positive.")
        if self.max_width < self.min_width or self.max_height < self.min_height:
            raise ImageValidationError("Maximum dimensions must be >= minimum dimensions.")
        if self.max_pixels <= 0:
            raise ImageValidationError("max_pixels must be positive.")
        if self.max_file_size_bytes <= 0:
            raise ImageValidationError("max_file_size_bytes must be positive.")
        if self.max_aspect_ratio < 1.0:
            raise ImageValidationError("max_aspect_ratio must be >= 1.0.")


@dataclass(frozen=True, slots=True)
class ImageLoadOptions:
    """Decoding and normalization options tuned for constrained RAM."""

    max_side: int | None = 1280
    apply_exif_transpose: bool = True
    ensure_even_dimensions: bool = False
    color_mode: ColorMode = "RGB"

    def __post_init__(self) -> None:
        if self.max_side is not None and self.max_side < 16:
            raise ImageValidationError("max_side must be None or >= 16.")
        if self.color_mode not in ("RGB", "GRAY"):
            raise ImageValidationError(f"Unsupported color_mode: {self.color_mode!r}.")


@dataclass(frozen=True, slots=True)
class ImageMetadata:
    """Lightweight metadata describing an inspected or loaded image."""

    width: int
    height: int
    channels: int
    format: str | None
    mode: str
    file_size_bytes: int | None
    exif_orientation: int | None
    source_name: str | None = None

    @property
    def estimated_rgb_bytes(self) -> int:
        """Estimated memory footprint in bytes if stored as ``uint8`` RGB."""
        return self.width * self.height * 3

    @property
    def pixel_count(self) -> int:
        """Total number of pixels (width * height)."""
        return self.width * self.height


def _validate_dimensions(
    width: int,
    height: int,
    policy: ImageValidationPolicy,
) -> None:
    if width < policy.min_width or height < policy.min_height:
        raise ImageValidationError(
            f"Image dimensions {width}x{height} are below minimum "
            f"{policy.min_width}x{policy.min_height}."
        )
    if width > policy.max_width or height > policy.max_height:
        raise ImageValidationError(
            f"Image dimensions {width}x{height} exceed maximum "
            f"{policy.max_width}x{policy.max_height}."
        )
    pixels = width * height
    if pixels > policy.max_pixels:
        raise ImageValidationError(
            f"Image pixel count {pixels:,} exceeds limit {policy.max_pixels:,}."
        )
    aspect_ratio = max(width / height, height / width)
    if aspect_ratio > policy.max_aspect_ratio:
        raise ImageValidationError(
            f"Image aspect ratio {aspect_ratio:.2f} exceeds maximum {policy.max_aspect_ratio:.2f}."
        )


def _prepare_stream(
    source: ImageSource,
    policy: ImageValidationPolicy,
) -> tuple[BinaryIO, bool, int | None, str | None]:
    """Return ``(stream, should_close, file_size_bytes, source_name)``."""
    if isinstance(source, str | Path):
        path = Path(source)
        if not path.exists():
            raise ImageLoadError(f"Image file does not exist: {path}")
        if not path.is_file():
            raise ImageLoadError(f"Image source is not a regular file: {path}")
        size_bytes = path.stat().st_size
        if size_bytes <= 0:
            raise ImageValidationError(f"Image file is empty: {path}")
        if size_bytes > policy.max_file_size_bytes:
            raise ImageValidationError(
                f"Image file size {size_bytes:,} bytes exceeds limit "
                f"{policy.max_file_size_bytes:,} bytes."
            )
        try:
            stream = path.open("rb")
        except OSError as exc:
            raise ImageLoadError(f"Unable to open image file {path}: {exc}") from exc
        return stream, True, size_bytes, str(path)

    if isinstance(source, bytes | bytearray | memoryview):
        size_bytes = len(source)
        if size_bytes <= 0:
            raise ImageValidationError("Image byte payload is empty.")
        if size_bytes > policy.max_file_size_bytes:
            raise ImageValidationError(
                f"Image payload size {size_bytes:,} bytes exceeds limit "
                f"{policy.max_file_size_bytes:,} bytes."
            )
        return io.BytesIO(bytes(source)), True, size_bytes, None

    if hasattr(source, "read"):
        size_bytes: int | None = None
        if hasattr(source, "seek") and hasattr(source, "tell"):
            try:
                current_pos = source.tell()
                source.seek(0, io.SEEK_END)
                end_pos = source.tell()
                source.seek(current_pos)
                size_bytes = end_pos - current_pos
            except (OSError, io.UnsupportedOperation):
                size_bytes = None
        if size_bytes is not None:
            if size_bytes <= 0:
                raise ImageValidationError("Image stream is empty.")
            if size_bytes > policy.max_file_size_bytes:
                raise ImageValidationError(
                    f"Image stream size {size_bytes:,} bytes exceeds limit "
                    f"{policy.max_file_size_bytes:,} bytes."
                )
        return source, False, size_bytes, getattr(source, "name", None)

    raise ImageLoadError(f"Unsupported image source type: {type(source).__name__}")


def _extract_exif_orientation(img: Image.Image) -> int | None:
    try:
        exif = img.getexif()
    except Exception:
        return None
    value = exif.get(_EXIF_ORIENTATION_TAG)
    return int(value) if isinstance(value, int) else None


def _channels_for_mode(mode: str) -> int:
    if mode in ("L", "1", "I", "F", "I;16"):
        return 1
    if mode == "LA":
        return 2
    if mode in ("RGB", "YCbCr", "LAB", "HSV"):
        return 3
    if mode in ("RGBA", "CMYK"):
        return 4
    return len(Image.getmodebands(mode))


def _open_and_validate_header(
    stream: BinaryIO,
    policy: ImageValidationPolicy,
    file_size_bytes: int | None,
    source_name: str | None,
) -> tuple[Image.Image, ImageMetadata]:
    """Open an image stream lazily and validate its header before pixel decode."""
    try:
        img = Image.open(stream)
    except Image.DecompressionBombError as exc:
        raise ImageValidationError(f"Image rejected as decompression bomb: {exc}") from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageLoadError(f"Failed to decode image header: {exc}") from exc

    img_format = img.format.upper() if img.format else None
    if img_format is None or img_format not in policy.allowed_formats:
        img.close()
        raise ImageValidationError(
            f"Unsupported image format {img_format!r}. "
            f"Allowed: {sorted(policy.allowed_formats)}."
        )

    width, height = img.size
    try:
        _validate_dimensions(width, height, policy)
    except ImageValidationError:
        img.close()
        raise

    orientation = _extract_exif_orientation(img)
    metadata = ImageMetadata(
        width=width,
        height=height,
        channels=_channels_for_mode(img.mode),
        format=img_format,
        mode=img.mode,
        file_size_bytes=file_size_bytes,
        exif_orientation=orientation,
        source_name=source_name,
    )
    return img, metadata


def _normalize_to_mode(img: Image.Image, color_mode: ColorMode) -> Image.Image:
    """Convert any Pillow image mode (palette, RGBA, 16-bit, etc.) cleanly to uint8."""
    target = "RGB" if color_mode == "RGB" else "L"

    if img.mode == target:
        return img

    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
        composited = Image.alpha_composite(background, rgba)
        return composited.convert(target)

    if img.mode in ("I", "I;16", "I;16L", "I;16B", "F"):
        arr = np.asarray(img, dtype=np.float32)
        if arr.size == 0 or not np.all(np.isfinite(arr)):
            raise ImageValidationError("Image contains empty or non-finite pixel values.")
        max_val = float(arr.max())
        if max_val > 255.0:
            arr = arr * (255.0 / 65535.0 if max_val <= 65535.0 else 255.0 / max_val)
        elif 0.0 < max_val <= 1.0 and img.mode == "F":
            arr = arr * 255.0
        uint8_arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
        gray = Image.fromarray(uint8_arr, mode="L")
        return gray.convert(target)

    return img.convert(target)


def _compute_target_size(
    width: int,
    height: int,
    max_side: int | None,
    ensure_even_dimensions: bool,
    min_side: int,
) -> tuple[int, int]:
    new_w, new_h = width, height
    if max_side is not None and max(width, height) > max_side:
        scale = max_side / max(width, height)
        new_w = max(1, int(round(width * scale)))
        new_h = max(1, int(round(height * scale)))

    if ensure_even_dimensions:
        new_w = new_w - (new_w % 2)
        new_h = new_h - (new_h % 2)
        new_w = max(2, new_w)
        new_h = max(2, new_h)

    if new_w < min_side or new_h < min_side:
        raise ImageValidationError(
            f"Resized dimensions {new_w}x{new_h} fell below minimum side {min_side}px."
        )
    return new_w, new_h


def inspect_image(
    source: ImageSource,
    *,
    policy: ImageValidationPolicy = ImageValidationPolicy(),
) -> ImageMetadata:
    """Validate an image header and return metadata without decoding all pixels."""
    stream, should_close, size_bytes, source_name = _prepare_stream(source, policy)
    try:
        img, metadata = _open_and_validate_header(stream, policy, size_bytes, source_name)
        img.close()
        return metadata
    finally:
        if should_close:
            stream.close()


def validate_image_array(
    image: np.ndarray,
    *,
    policy: ImageValidationPolicy = ImageValidationPolicy(),
    allowed_channels: tuple[int, ...] = (1, 3),
) -> None:
    """Validate an in-memory NumPy image array against shape, dtype, and budget rules."""
    if not isinstance(image, np.ndarray):
        raise ImageValidationError(f"Expected numpy.ndarray, got {type(image).__name__}.")
    if image.ndim not in (2, 3):
        raise ImageValidationError(f"Expected 2D or 3D image array, got {image.ndim}D.")
    if image.dtype not in (np.uint8, np.float32):
        raise ImageValidationError(
            f"Unsupported image dtype {image.dtype}. Expected uint8 or float32."
        )

    height, width = image.shape[:2]
    _validate_dimensions(width, height, policy)

    channels = 1 if image.ndim == 2 else image.shape[2]
    if channels not in allowed_channels:
        raise ImageValidationError(
            f"Unsupported channel count {channels}. Allowed: {allowed_channels}."
        )

    if image.dtype == np.float32 and not np.all(np.isfinite(image)):
        raise ImageValidationError("Float32 image contains NaN or Inf values.")


def load_image(
    source: ImageSource,
    *,
    policy: ImageValidationPolicy = ImageValidationPolicy(),
    options: ImageLoadOptions = ImageLoadOptions(),
) -> tuple[np.ndarray, ImageMetadata]:
    """Validate, decode, normalize, and optionally downscale an image.

    Returns a contiguous ``uint8`` NumPy array in ``RGB`` ``(H, W, 3)`` or
    ``GRAY`` ``(H, W)`` layout alongside metadata reflecting the returned array.
    """
    stream, should_close, size_bytes, source_name = _prepare_stream(source, policy)
    img: Image.Image | None = None
    try:
        img, header_meta = _open_and_validate_header(stream, policy, size_bytes, source_name)

        # Use JPEG DCT draft decoding to avoid full-resolution allocation on 8 GB M2.
        if (
            options.max_side is not None
            and header_meta.format == "JPEG"
            and max(header_meta.width, header_meta.height) > options.max_side
        ):
            img.draft(
                "RGB" if options.color_mode == "RGB" else "L",
                (options.max_side, options.max_side),
            )

        try:
            img.load()
        except Image.DecompressionBombError as exc:
            raise ImageValidationError(f"Image rejected as decompression bomb: {exc}") from exc
        except (OSError, ValueError, SyntaxError) as exc:
            raise ImageLoadError(f"Failed to decode image pixel data: {exc}") from exc

        if (
            options.apply_exif_transpose
            and header_meta.exif_orientation in _SWAP_DIMENSION_ORIENTATIONS | {2, 3, 4}
        ):
            img = ImageOps.exif_transpose(img)

        img = _normalize_to_mode(img, options.color_mode)

        target_w, target_h = _compute_target_size(
            img.width,
            img.height,
            options.max_side,
            options.ensure_even_dimensions,
            min(policy.min_width, policy.min_height),
        )
        if (target_w, target_h) != img.size:
            img = img.resize((target_w, target_h), resample=_RESAMPLING_LANCZOS)

        array = np.ascontiguousarray(np.asarray(img, dtype=np.uint8))
        channels = 1 if array.ndim == 2 else array.shape[2]
        final_meta = ImageMetadata(
            width=int(array.shape[1]),
            height=int(array.shape[0]),
            channels=int(channels),
            format=header_meta.format,
            mode="RGB" if options.color_mode == "RGB" else "L",
            file_size_bytes=header_meta.file_size_bytes,
            exif_orientation=header_meta.exif_orientation,
            source_name=header_meta.source_name,
        )
        return array, final_meta
    finally:
        if img is not None:
            img.close()
        if should_close:
            stream.close()


def load_image_pair(
    first: ImageSource,
    second: ImageSource,
    *,
    policy: ImageValidationPolicy = ImageValidationPolicy(),
    options: ImageLoadOptions = ImageLoadOptions(),
    match_size: bool = True,
) -> tuple[np.ndarray, np.ndarray, ImageMetadata, ImageMetadata]:
    """Load two images for motion/flow estimation with optional size matching."""
    frame_a, meta_a = load_image(first, policy=policy, options=options)
    frame_b, meta_b = load_image(second, policy=policy, options=options)

    if frame_a.shape != frame_b.shape:
        if not match_size:
            raise ImageValidationError(
                f"Image shapes do not match: {frame_a.shape} vs {frame_b.shape}."
            )
        target_size = (meta_a.width, meta_a.height)
        pil_mode = "RGB" if options.color_mode == "RGB" else "L"
        resized = Image.fromarray(frame_b, mode=pil_mode).resize(
            target_size,
            resample=_RESAMPLING_LANCZOS,
        )
        frame_b = np.ascontiguousarray(np.asarray(resized, dtype=np.uint8))
        meta_b = ImageMetadata(
            width=meta_a.width,
            height=meta_a.height,
            channels=meta_a.channels,
            format=meta_b.format,
            mode=meta_b.mode,
            file_size_bytes=meta_b.file_size_bytes,
            exif_orientation=meta_b.exif_orientation,
            source_name=meta_b.source_name,
        )

    return frame_a, frame_b, meta_a, meta_b
