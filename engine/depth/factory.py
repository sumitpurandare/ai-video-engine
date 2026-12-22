"""Factories for selecting depth-estimation backends."""

from __future__ import annotations

from pathlib import Path

from engine.depth import ClassicalDepthEstimator, DepthAnythingV2Estimator, DepthEstimator


def build_depth_estimator(
    backend: str,
    *,
    model_path: str | Path = Path("models/depth-anything-v2-small"),
    device: str = "auto",
) -> DepthEstimator:
    """Create the requested depth backend without loading model weights yet."""
    if backend == "classical":
        return ClassicalDepthEstimator(proxy_scale=0.5)
    if backend == "depth-anything-v2":
        return DepthAnythingV2Estimator(model_path=model_path, device=device)  # type: ignore[arg-type]
    raise ValueError(f"Unsupported depth backend: {backend!r}")
