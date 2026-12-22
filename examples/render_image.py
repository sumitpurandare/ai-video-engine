"""Generate an MP4 from one image using selectable depth and 2.5D parallax."""

from __future__ import annotations

import argparse
from pathlib import Path

from engine.core import ImageLoadOptions, load_image
from engine.depth import ClassicalDepthEstimator, DepthAnythingV2Estimator, DepthEstimator
from engine.interpolation import OpenCVFrameInterpolator, interpolate_frames
from engine.motion import (
    CameraPose,
    KeyframeMotionPlanner,
    MotionKeyframe,
    MotionPlanRequest,
    ParallaxConfig,
    generate_parallax_frames,
)
from engine.rendering import FFmpegVideoRenderer


def build_depth_estimator(
    backend: str,
    *,
    model_path: Path = Path("models/depth-anything-v2-small"),
    device: str = "auto",
) -> DepthEstimator:
    """Create the requested depth backend without loading model weights yet."""
    if backend == "classical":
        return ClassicalDepthEstimator(proxy_scale=0.5)
    if backend == "depth-anything-v2":
        return DepthAnythingV2Estimator(model_path=model_path, device=device)  # type: ignore[arg-type]
    raise ValueError(f"Unsupported depth backend: {backend!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("output/parallax.mp4"))
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--pan-x", type=float, default=0.04)
    parser.add_argument("--zoom", type=float, default=1.06)
    parser.add_argument(
        "--depth-backend",
        choices=("classical", "depth-anything-v2"),
        default="classical",
        help="Depth estimator; neural mode requires local Depth Anything V2 weights.",
    )
    parser.add_argument(
        "--depth-model-path",
        type=Path,
        default=Path("models/depth-anything-v2-small"),
        help="Local Depth Anything V2 checkpoint directory.",
    )
    parser.add_argument(
        "--depth-device",
        choices=("auto", "mps", "cpu"),
        default="auto",
        help="Inference device for Depth Anything V2.",
    )
    parser.add_argument(
        "--interpolate-2x",
        action="store_true",
        help="Double output FPS using classical optical flow",
    )
    args = parser.parse_args()

    # Keep neural inference conservative on 8 GB Apple Silicon; classical mode
    # retains the existing 1280 px image-loading default.
    max_side = 768 if args.depth_backend == "depth-anything-v2" else 1280
    image, metadata = load_image(
        str(args.input),
        options=ImageLoadOptions(max_side=max_side),
    )
    estimator = build_depth_estimator(
        args.depth_backend,
        model_path=args.depth_model_path,
        device=args.depth_device,
    )
    depth_result = estimator.estimate(image)
    print(
        f"Depth backend: {depth_result.backend} "
        f"(learned_model={depth_result.is_learned_model}, "
        f"device={depth_result.metadata.get('device', 'cpu/classical')})"
    )

    plan = KeyframeMotionPlanner().plan(
        MotionPlanRequest(
            duration_sec=args.duration,
            fps=args.fps,
            frame_width=metadata.width,
            frame_height=metadata.height,
            keyframes=(
                MotionKeyframe(0.0, CameraPose()),
                MotionKeyframe(
                    args.duration,
                    CameraPose(pan_x=args.pan_x, zoom=args.zoom),
                ),
            ),
        )
    )
    frames = (
        item.frame
        for item in generate_parallax_frames(
            image,
            depth_result.depth,
            plan,
            config=ParallaxConfig(),
        )
    )
    output_fps = args.fps
    if args.interpolate_2x:
        frames = interpolate_frames(frames, OpenCVFrameInterpolator())
        output_fps *= 2

    result = FFmpegVideoRenderer().render(
        frames,
        args.output,
        fps=output_fps,
        width=metadata.width,
        height=metadata.height,
    )
    print(f"Rendered video: {result.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
