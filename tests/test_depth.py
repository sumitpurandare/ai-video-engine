"""Unit tests for depth normalization, validation, loading, and estimators."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from engine.core.exceptions import DepthError
from engine.depth import (
    ClassicalDepthEstimator,
    DepthEstimator,
    DepthNormalizationOptions,
    OptionalModelDepthAdapter,
    SuppliedDepthEstimator,
    load_depth_map,
    normalize_depth_map,
    validate_depth_array,
)


def _make_gradient_image(height: int = 96, width: int = 128) -> np.ndarray:
    y = np.linspace(0, 255, height, dtype=np.uint8)[:, None]
    x = np.linspace(0, 255, width, dtype=np.uint8)[None, :]
    r = np.broadcast_to(x, (height, width))
    g = np.broadcast_to(y, (height, width))
    b = ((r.astype(np.uint16) + g.astype(np.uint16)) // 2).astype(np.uint8)
    return np.ascontiguousarray(np.stack([r, g, b], axis=-1))


def test_estimators_conform_to_protocol() -> None:
    supplied = SuppliedDepthEstimator(np.zeros((32, 32), dtype=np.float32))
    classical = ClassicalDepthEstimator()
    adapter = OptionalModelDepthAdapter()

    for estimator in (supplied, classical, adapter):
        assert isinstance(estimator, DepthEstimator)

    assert not supplied.is_learned_model
    assert not classical.is_learned_model
    assert adapter.is_learned_model


def test_normalize_depth_map_ranges_inversion_and_constant() -> None:
    raw = np.linspace(10.0, 210.0, 32 * 48, dtype=np.float64).reshape(32, 48)
    norm = normalize_depth_map(raw)
    assert norm.shape == (32, 48)
    assert norm.dtype == np.float32
    assert norm.flags["C_CONTIGUOUS"]
    assert float(norm.min()) == pytest.approx(0.0)
    assert float(norm.max()) == pytest.approx(1.0)

    inverted = normalize_depth_map(raw, options=DepthNormalizationOptions(invert=True))
    assert float(inverted[0, 0]) == pytest.approx(1.0)
    assert float(inverted[-1, -1]) == pytest.approx(0.0)

    constant = np.full((32, 48), 42.0, dtype=np.float32)
    flat = normalize_depth_map(
        constant,
        options=DepthNormalizationOptions(constant_fill_value=0.3),
    )
    assert np.allclose(flat, 0.3)


def test_normalize_depth_map_percentile_clipping_and_resizing() -> None:
    raw = np.linspace(0.0, 1.0, 64 * 64, dtype=np.float32).reshape(64, 64)
    raw[0, 0] = -100.0
    raw[-1, -1] = 100.0

    clipped = normalize_depth_map(
        raw,
        target_size=(80, 48),
        options=DepthNormalizationOptions(clip_percentiles=(2.0, 98.0), smoothing_sigma=1.0),
    )
    assert clipped.shape == (48, 80)
    assert clipped.dtype == np.float32
    assert float(clipped.min()) >= 0.0
    assert float(clipped.max()) <= 1.0
    # Outlier should not squash interior depth variation across rows to ~0.5.
    assert float(clipped[40, 40] - clipped[8, 40]) > 0.5


def test_normalize_depth_map_handles_invalid_values() -> None:
    arr = np.linspace(0.0, 10.0, 32 * 32, dtype=np.float32).reshape(32, 32)
    arr[5, 5] = np.nan
    arr[6, 6] = np.inf

    with pytest.raises(DepthError, match="NaN or Inf"):
        normalize_depth_map(arr)

    repaired = normalize_depth_map(
        arr,
        options=DepthNormalizationOptions(invalid_value_strategy="replace_median"),
    )
    assert np.all(np.isfinite(repaired))
    assert float(repaired.min()) == pytest.approx(0.0)
    assert float(repaired.max()) == pytest.approx(1.0)

    all_nan = np.full((32, 32), np.nan, dtype=np.float32)
    with pytest.raises(DepthError, match="no finite values"):
        normalize_depth_map(
            all_nan,
            options=DepthNormalizationOptions(invalid_value_strategy="replace_median"),
        )


def test_validate_depth_array_rejects_bad_inputs() -> None:
    with pytest.raises(DepthError, match="shape"):
        validate_depth_array(np.zeros((32, 32, 3), dtype=np.float32))

    with pytest.raises(DepthError, match="dtype"):
        validate_depth_array(np.zeros((32, 32), dtype=np.bool_))

    with pytest.raises(DepthError, match="empty"):
        validate_depth_array(np.zeros((0, 0), dtype=np.float32))

    with pytest.raises(DepthError, match="dimensions"):
        validate_depth_array(np.zeros((8, 8), dtype=np.float32))

    single_ch = validate_depth_array(np.zeros((32, 48, 1), dtype=np.uint16))
    assert single_ch.shape == (32, 48)


def test_load_depth_map_from_npy_and_16bit_png(tmp_path: Path) -> None:
    raw = np.linspace(0.0, 1.0, 40 * 60, dtype=np.float32).reshape(40, 60)
    npy_path = tmp_path / "depth.npy"
    np.save(npy_path, raw)

    loaded_npy = load_depth_map(npy_path, target_size=(80, 64))
    assert loaded_npy.shape == (64, 80)
    assert loaded_npy.dtype == np.float32
    assert float(loaded_npy.min()) == pytest.approx(0.0)
    assert float(loaded_npy.max()) == pytest.approx(1.0)

    # 16-bit PNG preserves precision above 8-bit levels.
    png_16 = (raw * 65535.0).astype(np.uint16)
    png_buf = io.BytesIO()
    Image.fromarray(png_16).save(png_buf, format="PNG")
    loaded_png = load_depth_map(png_buf.getvalue())
    assert loaded_png.shape == (40, 60)
    assert loaded_png.dtype == np.float32
    assert np.allclose(loaded_png, raw, atol=1e-3)


def test_load_depth_map_missing_and_corrupt_errors(tmp_path: Path) -> None:
    with pytest.raises(DepthError, match="missing"):
        load_depth_map(None)  # type: ignore[arg-type]

    with pytest.raises(DepthError, match="does not exist"):
        load_depth_map(tmp_path / "absent.npy")

    corrupt = tmp_path / "bad.png"
    corrupt.write_bytes(b"not-a-depth-map")
    with pytest.raises(DepthError, match="Failed to decode"):
        load_depth_map(corrupt)


def test_supplied_depth_estimator_resizes_to_match_image() -> None:
    image = _make_gradient_image(height=80, width=120)
    small_depth = np.linspace(0.0, 255.0, 32 * 48, dtype=np.uint8).reshape(32, 48)

    result = SuppliedDepthEstimator(small_depth).estimate(image)
    assert result.depth.shape == (80, 120)
    assert result.source_shape == (80, 120)
    assert result.backend == "supplied"
    assert result.is_learned_model is False


def test_classical_depth_estimator_produces_normalized_ground_plane_bias() -> None:
    image = np.full((120, 160, 3), 128, dtype=np.uint8)
    result = ClassicalDepthEstimator(proxy_scale=0.5).estimate(image)

    assert result.depth.shape == (120, 160)
    assert result.depth.dtype == np.float32
    assert result.backend == "classical_heuristic"
    assert result.is_learned_model is False
    # With vertical prior dominant, bottom row should be closer (> top row).
    assert float(result.depth[-5:, :].mean()) > float(result.depth[:5, :].mean())


def test_optional_model_depth_adapter_no_download_and_injected_callable() -> None:
    image = _make_gradient_image(height=48, width=64)
    unconfigured = OptionalModelDepthAdapter(model_name="demo-depth")
    assert not unconfigured.is_available
    with pytest.raises(DepthError, match="Automatic model downloads are disabled"):
        unconfigured.estimate(image)

    def fake_predictor(img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        return np.linspace(0.0, 5.0, h * w, dtype=np.float32).reshape(h, w)

    configured = OptionalModelDepthAdapter(model_name="fake-local", predictor=fake_predictor)
    assert configured.is_available
    result = configured.estimate(image)
    assert result.depth.shape == (48, 64)
    assert result.is_learned_model is True
    assert float(result.depth.min()) == pytest.approx(0.0)
    assert float(result.depth.max()) == pytest.approx(1.0)
