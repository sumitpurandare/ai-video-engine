"""Tests for the end-to-end image rendering example."""

from pathlib import Path

import pytest

from engine.depth import ClassicalDepthEstimator, DepthAnythingV2Estimator
from examples.render_image import build_depth_estimator


def test_build_classical_depth_estimator() -> None:
    estimator = build_depth_estimator("classical")
    assert isinstance(estimator, ClassicalDepthEstimator)
    assert estimator.is_learned_model is False


def test_build_depth_anything_v2_estimator_is_lazy() -> None:
    estimator = build_depth_estimator(
        "depth-anything-v2",
        model_path=Path("models/depth-anything-v2-small"),
        device="mps",
    )
    assert isinstance(estimator, DepthAnythingV2Estimator)
    assert estimator.is_learned_model is True
    assert estimator.device == "mps"
    assert estimator._model is None


def test_build_depth_estimator_rejects_unknown_backend() -> None:
    with pytest.raises(ValueError, match="Unsupported depth backend"):
        build_depth_estimator("unknown")
