# Architecture

## Layer boundaries

1. **API (`engine/api`):** validates external requests and reports honest runtime capabilities.
2. **Core (`engine/core`):** shared exceptions, validation policies, and memory-safe image loading (`uint8` RGB canonical layout).
3. **Depth (`engine/depth`):** replaceable `DepthEstimator` protocol, validation/normalization utilities, precision-preserving depth map loader, classical heuristic approximation, and unconfigured pretrained-model adapter hook.
4. **Motion (`engine/motion`):** optical flow (`DIS`/`FARNEBACK`), backend-agnostic motion-planning protocol with lazy sampling, and depth-aware 2.5D parallax rendering.
5. **Interpolation (`engine/interpolation`):** frame interpolation algorithms and model adapters (planned).
6. **Generation adapters:** optional local or remote generative models isolated behind interfaces (planned).
7. **Rendering (`engine/rendering`):** FFmpeg subprocess orchestration, raw RGB frame streaming, H.264 encoding, and output validation.

## Data conventions

- **Images:** contiguous `uint8` RGB `(H, W, 3)` (or `GRAY` `(H, W)`) at module boundaries; default `max_side=1280` for Apple Silicon M2 (8 GB unified memory).
- **Optical flow:** contiguous `float32` `(H, W, 2)` `(dx, dy)` in source pixel units; supports proxy-scale estimation.
- **Depth maps:** contiguous `float32` `(H, W)` normalized to `[0.0, 1.0]`, where `0.0` = far background and `1.0` = near foreground.
- **Parallax frames:** yielded lazily via `Iterator[ParallaxFrame]` to avoid allocating full clip buffers in RAM.
- **Rendered video:** H.264 MP4; input frames are raw RGB24 and are streamed to FFmpeg stdin.

## Rendering pipeline

1. Select `h264_videotoolbox` when the local FFmpeg build advertises it; otherwise select `libx264`.
2. Start FFmpeg with raw RGB24 input, declared frame size and frame rate.
3. Validate each frame's dtype and exact shape, then write it to stdin before requesting the next frame.
4. Close stdin, wait for FFmpeg, capture diagnostics, and verify that a non-empty MP4 exists.
5. On iterator, pipe, or process failure, terminate the child process and raise `VideoRenderError`.

The renderer uses a temporary file for stderr to avoid pipe-buffer deadlocks and does not buffer frame sequences. Odd source dimensions are padded to even dimensions by FFmpeg for H.264 compatibility.

## Execution modes

- **Local:** run CPU-friendly processing and development workflows on a laptop (e.g., Apple M2 8 GB).
- **Remote inference:** submit heavy model inference to a separately managed GPU worker.
- **Hybrid:** orchestrate locally while routing selected model tasks to a remote worker.

## Design constraints & known limitations

- API handlers must not contain image-processing algorithms.
- Algorithms must be independently testable without GPU access or model downloads.
- Model downloads and weights must never be required for importing the base package.
- Classical depth approximation is heuristic and not equivalent to trained AI monocular depth.
- 2.5D parallax cannot invent true hidden background geometry; large motions can expose seam artifacts.
- FFmpeg is an external system dependency and must be installed separately.
- The CLI renderer is a local single-process workflow; public multi-user generation needs background jobs and resource limits.
