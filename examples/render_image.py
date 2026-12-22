"""Generate an MP4 from one image using classical depth and 2.5D parallax."""

from __future__ import annotations

import argparse
from pathlib import Path

from engine.core import load_image
from engine.depth import ClassicalDepthEstimator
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("output/parallax.mp4"))
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--pan-x", type=float, default=0.04)
    parser.add_argument("--zoom", type=float, default=1.06)
    parser.add_argument(
        "--interpolate-2x",
        action="store_true",
        help="Double output FPS using classical optical flow",
    )
    args = parser.parse_args()

    image, metadata = load_image(str(args.input))
    depth = ClassicalDepthEstimator(proxy_scale=0.5).estimate(image).depth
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
        for item in generate_parallax_frames(image, depth, plan, config=ParallaxConfig())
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
