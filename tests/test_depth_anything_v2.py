"""Tests for the optional local Depth Anything V2 adapter."""

from pathlib import Path

import numpy as np
import pytest

from engine.core.exceptions import DepthError
from engine.depth import DepthAnythingV2Estimator


def test_depth_anything_v2_is_lazy_and_does_not_download(tmp_path: Path) -> None:
    missing = tmp_path / "missing-model"
    estimator = DepthAnythingV2Estimator(missing)

    assert not estimator.is_available
    image = np.zeros((24, 32, 3), dtype=np.uint8)
    with pytest.raises(DepthError, match="automatic downloads are disabled"):
        estimator.estimate(image)


def test_depth_anything_v2_rejects_invalid_device(tmp_path: Path) -> None:
    with pytest.raises(DepthError, match="Unsupported depth device"):
        DepthAnythingV2Estimator(tmp_path, device="cuda")  # type: ignore[arg-type]


def test_depth_anything_v2_reports_optional_dependency_when_checkpoint_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A local directory is enough to pass the checkpoint-path check. The test
    # blocks heavyweight optional imports so the core test suite stays lightweight.
    estimator = DepthAnythingV2Estimator(tmp_path)
    assert estimator.is_available

    import builtins

    original_import = builtins.__import__

    def guarded_import(name: str, *args: object, **kwargs: object):
        if name == "torch" or name.startswith("transformers"):
            raise ImportError("blocked optional dependency for test")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    image = np.zeros((24, 32, 3), dtype=np.uint8)
    with pytest.raises(DepthError, match="optional 'depth-ai' dependencies"):
        estimator.estimate(image)
