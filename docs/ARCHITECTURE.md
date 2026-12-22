# Architecture

## Layer boundaries

1. **API (`engine/api`):** validates external requests and reports honest runtime capabilities.
2. **Core (`engine/core`):** shared exceptions, validation policies, and memory-safe image loading (`uint8` RGB canonical layout).
3. **Depth (`engine/depth`):** replaceable `DepthEstimator` protocol, validation/normalization utilities, precision-preserving depth map loader, classical heuristic approximation, and unconfigured pretrained-model adapter hook.
4. **Motion (`engine/motion`):** optical flow (`DIS`/`FARNEBACK`), backend-agnostic motion-planning protocol with lazy sampling, and depth-aware 2.5D parallax rendering.
5. **Interpolation (`engine/interpolation`):** frame interpolation algorithms and model adapters (planned).
6. **Generation adapters:** optional local or remote generative models isolated behind interfaces (planned).
7. **Rendering (`engine/rendering`):** streaming frame composition, encoding, output validation, and metadata (planned).

## Data conventions

- **Images:** contiguous `uint8` RGB `(H, W, 3)` (or `GRAY` `(H, W)`) at module boundaries; default `max_side=1280` for Apple Silicon M2 (8 GB unified memory).
- **Optical flow:** contiguous `float32` `(H, W, 2)` `(dx, dy)` in source pixel units; supports proxy-scale estimation.
- **Depth maps:** contiguous `float32` `(H, W)` normalized to **`[0.0, 1.0]`**, where **`0.0` = far background** and **`1.0` = near foreground**. Metric depth maps (`0 = near`) can be inverted with `DepthNormalizationOptions(invert=True)`.
- **Parallax frames:** yielded lazily via `Iterator[ParallaxFrame]` to avoid allocating full clip buffers in RAM.

## Depth estimation and parallax pipeline

1. Load and validate image header/pixels (`engine.core.media.load_image`).
2. Obtain normalized `float32` depth from:
   - `SuppliedDepthEstimator` (external `.npy`, 16-bit/float image, or NumPy array),
   - `ClassicalDepthEstimator` (lightweight non-AI heuristic: ground-plane prior + Sobel sharpness + subtle center prior), or
   - `OptionalModelDepthAdapter` (future local pretrained monocular depth model callable; never auto-downloads weights).
3. Generate a lazy `MotionPlan` (`CameraPose` samples over time).
4. Precompute coordinate grids (`grid_x`, `grid_y`), smoothed depth, and optional disocclusion edge mask **once** per sequence inside `engine.motion.parallax`.
5. For each sampled pose, compute clamped inverse-warp offsets pivoted around `pivot_depth` so foreground and background respond differently to pan, zoom, and rotation, warp via `cv2.remap`, and optionally apply `"soft_fill"` or `"inpaint"` disocclusion smoothing.

## Execution modes

- **Local:** run CPU-friendly processing and development workflows on a laptop (e.g., Apple M2 8 GB).
- **Remote inference:** submit heavy model inference to a separately managed GPU worker.
- **Hybrid:** orchestrate locally while routing selected model tasks to a remote worker.

## Design constraints & known limitations

- API handlers must not contain image-processing algorithms.
- Algorithms must be independently testable without GPU access or model downloads.
- Model downloads and weights must never be required for importing the base package.
- Classical depth approximation is heuristic and not equivalent to trained AI monocular depth.
- 2.5D parallax cannot invent true hidden background geometry; large motions expose seam artifacts even with `soft_fill` / `inpaint`.
- Long-running generation must move to background jobs before public multi-user deployment.
- Report actual model/device/runtime capabilities; do not promise unsupported work.
