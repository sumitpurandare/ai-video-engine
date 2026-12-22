# AI Video Engine

A local-first, hybrid AI video-generation engine. The project starts with inspectable computer-vision primitives and a modular pipeline, then grows toward learned motion models and optional open-weight video-generation backends.

## Project principles

- **Local-first:** development and lightweight processing should run on a developer machine.
- **Composable:** algorithms, model adapters, orchestration, API, and rendering remain separate.
- **Honest capabilities:** endpoints report implemented features; planned AI generation is never presented as available.
- **Hybrid compute:** optional remote GPU workers can be added behind the same interfaces.
- **Commercially careful:** model weights, datasets, and dependencies must have reviewed licenses before commercial use.

## Current status

Implemented today (CPU-friendly, zero model downloads, zero paid APIs):

- FastAPI service with `/health` and honest `/capabilities`.
- Memory-safe image validation and loading (`engine.core.media`).
- Classical OpenCV optical flow (`DIS` and `FARNEBACK`) with proxy-scale support.
- Backend-agnostic motion-planning interface and lazy frame sampling.
- Modular depth interface, normalization/loading, classical depth heuristic, and optional local Depth Anything V2 Small adapter.
- Depth-aware 2.5D parallax frame generator with occlusion handling and lazy iteration.
- Streaming FFmpeg H.264 MP4 renderer consuming lazy RGB frames.
- Lazy 2x frame-rate interpolation using bidirectional OpenCV optical flow.

**Not implemented yet:** real AI image-to-video / text-to-video inference, provider adapters, and bundled pretrained monocular depth weights. The video-generation request/result contract is in place, but it does not synthesize video. Neural frame interpolation is not implemented.

### Capability reporting (`GET /capabilities`)

| Capability flag | Status | Notes |
| :--- | :---: | :--- |
| `optical_flow` | `true` | Classical OpenCV `DIS` and `FARNEBACK` |
| `depth_estimation_classical` | `true` | Lightweight heuristic & supplied depth normalization |
| `depth_estimation_neural` | `true` | Optional local Depth Anything V2 adapter; requires separately installed weights and `depth-ai` extra |
| `parallax` | `true` | Lazy 2.5D depth-aware camera warping |
| `frame_interpolation` | `true` | Classical bidirectional OpenCV optical-flow midpoint; not neural |
| `video_rendering` | `true` | Streaming FFmpeg H.264 MP4 encoding |
| `image_to_video` | `false` | Future local/remote model adapter |
| `text_to_video` | `false` | Future local/remote model adapter |

## Installation

- Python 3.10+ (CI uses Python 3.12)
- Install FFmpeg separately and ensure `ffmpeg` is on `PATH`.
- Install Python dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

## Quick start

Start the API:

```bash
uvicorn engine.api.main:app --reload
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/capabilities
```

Run tests and lint:

```bash
pytest
ruff check .
```

## Generate an MP4 from one image

The CLI estimates depth, plans a gentle camera move, lazily generates parallax frames, and pipes each RGB frame directly to FFmpeg. Classical depth remains the default:

```bash
python examples/render_image.py \
  --input samples/landscape.jpg \
  --output output/landscape-classical.mp4 \
  --duration 4 \
  --fps 24
```

To use the local Depth Anything V2 checkpoint on Apple MPS:

```bash
pip install -e ".[depth-ai]"
python examples/render_image.py \
  --input samples/landscape.jpg \
  --output output/landscape-ai-depth.mp4 \
  --depth-backend depth-anything-v2 \
  --depth-model-path models/depth-anything-v2-small \
  --depth-device auto \
  --duration 4 \
  --fps 24
```

The neural path loads images with a 768 px maximum side by default to limit memory
pressure on 8 GB Apple Silicon. Use `--depth-device cpu` if MPS runs out of memory.
The model weights are never downloaded automatically. The command prints the selected
depth backend and device before rendering.

Optional 2x frame-rate interpolation remains available with `--interpolate-2x`;
it uses classical OpenCV optical flow, not a neural interpolation model.

The renderer selects `h264_videotoolbox` when FFmpeg advertises it; otherwise it uses `libx264`. To use the renderer directly:

```python
from engine.rendering import FFmpegVideoRenderer

renderer = FFmpegVideoRenderer()
renderer.render(
    (frame for frame in lazy_rgb_frames),
    "output/video.mp4",
    fps=24,
    width=1280,
    height=720,
)
```

Frames must be contiguous-compatible `uint8` RGB arrays with a consistent `(height, width, 3)` shape. The renderer converts each frame to bytes only as it is written to FFmpeg; it does not retain the full sequence. Odd dimensions are padded to even dimensions for broad H.264 compatibility.

## Optional AI depth estimation (Depth Anything V2)

The core installation remains lightweight. To enable the optional Hugging Face
Depth Anything V2 Small backend, install the extra dependencies:

```bash
pip install -e ".[depth-ai]"
```

Obtain a Depth Anything V2 Small checkpoint separately, review its model-card
license and terms, and place the processor and model files in a local directory.
The engine never downloads weights automatically.

For direct Python use:

```python
from engine.core import ImageLoadOptions, load_image
from engine.depth import DepthAnythingV2Estimator

image, _ = load_image(
    "input.jpg",
    options=ImageLoadOptions(max_side=768),
)
estimator = DepthAnythingV2Estimator(
    "models/depth-anything-v2-small",
    device="auto",  # prefers Apple MPS when available, otherwise CPU
)
result = estimator.estimate(image)
depth = result.depth  # float32 [0, 1], 0 = far, 1 = near
```

## Depth and parallax limitations

- `ClassicalDepthEstimator` is a lightweight **non-AI heuristic** combining a vertical ground-plane prior, local sharpness/contrast and a gentle center prior. It is not a trained monocular depth model.
- `SuppliedDepthEstimator` accepts external depth maps normalized to `float32 [0.0, 1.0]` (`0.0 = far`, `1.0 = near`).
- Depth-aware parallax is a 2.5D image-warping effect, not generative AI video synthesis or real object animation.
- Large camera displacements expose background regions that cannot be hallucinated accurately; occlusion handling softens seams rather than generating semantic detail.
- Classical heuristic depth can misorder objects in cluttered scenes.
- The OpenCV interpolation baseline is classical optical-flow warping and blending. Occlusions, large motion and deformation can cause ghosting; it is not equivalent to learned frame interpolation.

## Next development milestones

1. Implement a hosted image-to-video adapter with asynchronous job polling and artifact download.
2. Add text-to-video and optional remote GPU workers behind the same interface, subject to model licensing and hardware constraints.

## Repository layout

```text
engine/
  api/            FastAPI routes and schemas
  core/           Exceptions, image validation, and memory-safe loading
  depth/          Depth protocol, loader, and estimators
  motion/         Optical flow, motion planning, and parallax
  interpolation/  Frame interpolation protocol and OpenCV baseline
  rendering/      Streaming FFmpeg video encoding
examples/         End-to-end local rendering example
tests/
docs/
```

## License

No license has been added yet. Until a license is chosen, do not assume that the repository is open for reuse or redistribution.


## Video-generation adapter contract (foundation only)

The `engine.video_generation` package defines a provider-neutral contract:

- `VideoGenerationRequest` validates task type, prompt, optional RGB image, output path, duration, frame rate, dimensions, and seed.
- `VideoGenerator` is a runtime-checkable protocol implemented by future local or hosted providers.
- `VideoGenerationResult` describes the generated local artifact and provider metadata.

This layer intentionally contains no provider SDK, API key handling, network calls, or fake video output. The next implementation will add a real hosted image-to-video adapter with explicit credentials, asynchronous job polling, download validation, timeouts, and clear error handling. Provider selection is kept separate so costs, terms, and endpoint behavior can be reviewed before integration.
