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

**Not implemented yet:** a verified end-to-end AI video-generation workflow, a bundled model/workflow, and bundled pretrained monocular depth weights. A ComfyUI HTTP adapter is available, but it requires a separately running ComfyUI server and a compatible API-format workflow. Neural frame interpolation is not implemented.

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

## Optional ComfyUI video-generation adapter

The optional ComfyUI adapter submits an API-format workflow to a running ComfyUI server,
waits for the prompt history entry, and downloads a video artifact. It does not install
ComfyUI, download model weights, or provide a model workflow.

Export your workflow from ComfyUI in **API format** and configure the node IDs/input
names that accept the prompt and (for image-to-video) uploaded image:

```python
from engine.video_generation import (
    ComfyUIVideoGenerator,
    VideoGenerationRequest,
)

generator = ComfyUIVideoGenerator(
    "http://127.0.0.1:8188",
    "workflows/image-to-video-api.json",
    prompt_node_id="6",
    prompt_input="text",
    image_node_id="LoadImageNodeId",
    image_input="image",
    max_wait_seconds=900,
)
request = VideoGenerationRequest(
    task="image-to-video",
    prompt="A slow cinematic camera move; preserve the subject.",
    image=rgb_uint8_image,
    output_path="output/generated.mp4",
    duration_seconds=4,
    fps=24,
)
result = generator.generate(request)
print(result.video_path)
```

For text-to-video, configure `prompt_node_id` and omit `image_node_id`.
The workflow must include a video-saving output node whose history exposes a
`videos` or `gifs` artifact. Node IDs and input names are workflow-specific;
the adapter deliberately does not assume a particular model or custom-node pack.

The adapter uses ComfyUI's HTTP endpoints for image upload, prompt submission,
history polling, and artifact retrieval. See the
[ComfyUI server routes](https://github.com/Comfy-Org/ComfyUI/blob/master/server.py).
Keep the server on a trusted network; this adapter does not implement authentication
or TLS termination. Do not expose an unauthenticated ComfyUI instance to the public
internet.

This is an integration layer, not proof that a model runs on a particular machine.
Your M2 with 8 GB RAM may host the client while inference runs on a separately
provisioned GPU server. No paid provider is configured by default.

## Next development milestones

1. Add a maintained, versioned reference workflow for one permissively licensed video model.
2. Verify a complete image-to-video run against a real ComfyUI server and expose job progress through the API.
3. Add text-to-video workflow coverage and capability reporting only after real inference is exercised.

## Repository layout

```text
engine/
  api/            FastAPI routes and schemas
  core/           Exceptions, image validation, and memory-safe loading
  depth/          Depth protocol, loader, and estimators
  motion/         Optical flow, motion planning, and parallax
  interpolation/  Frame interpolation protocol and OpenCV baseline
  rendering/      Streaming FFmpeg video encoding
  video_generation/  Provider contracts and optional ComfyUI adapter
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

The ComfyUI adapter is an optional HTTP client. It expects a separately running ComfyUI server and a user-supplied API-format workflow; it does not bundle weights, assume a model, or claim that generation is available until a real workflow has been exercised. Provider-specific upload, polling, and artifact retrieval remain isolated from the core request/result contracts.


## Architecture

See the [High-Level and Low-Level Architecture Overview](docs/architecture/overview.md) for system context, component structure, request flow, runtime deployment, design principles, and implementation status.
