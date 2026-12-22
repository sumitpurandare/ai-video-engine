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
- Classical OpenCV optical flow (`DIS` and `FARNEBACK`) with proxy-scale support (`engine.motion.flow`).
- Backend-agnostic motion-planning interface and lazy frame sampling (`engine.motion.planning`).
- Modular depth interface, normalization/loading, classical depth heuristic, and optional model adapter (`engine.depth`).
- Depth-aware 2.5D parallax frame generator with occlusion handling and lazy iteration (`engine.motion.parallax`).

**Not implemented yet:** realistic AI image-to-video / text-to-video generation, bundled pretrained monocular depth weights, learned frame interpolation, and FFmpeg video rendering.

## Quick start

Python 3.10+ is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
uvicorn engine.api.main:app --reload
```

Check the service:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/capabilities
```

Run tests and lint:

```bash
pytest
ruff check .
```

## Example: depth-aware parallax (lazy frame sequence)

```python
from engine.core import load_image
from engine.depth import ClassicalDepthEstimator
from engine.motion import (
    CameraPose,
    KeyframeMotionPlanner,
    MotionKeyframe,
    MotionPlanRequest,
    ParallaxConfig,
    generate_parallax_frames,
)

image, meta = load_image("sample.jpg")  # max_side=1280 by default for 8 GB M2
depth_result = ClassicalDepthEstimator(proxy_scale=0.5).estimate(image)

plan = KeyframeMotionPlanner().plan(
    MotionPlanRequest(
        duration_sec=2.0,
        fps=24.0,
        frame_width=meta.width,
        frame_height=meta.height,
        keyframes=(
            MotionKeyframe(0.0, CameraPose()),
            MotionKeyframe(2.0, CameraPose(pan_x=0.04, zoom=1.06)),
        ),
    )
)

for item in generate_parallax_frames(image, depth_result.depth, plan, config=ParallaxConfig()):
    # Process or stream item.frame (uint8 RGB) directly to a future renderer
    ...
```

## Classical depth vs. AI monocular depth

- `ClassicalDepthEstimator` is a lightweight **non-AI heuristic** combining a vertical ground-plane prior, local sharpness/contrast (Sobel magnitude), and a gentle center prior. It runs quickly on Apple Silicon M2 CPU with no weights, but cannot understand true 3D semantics (e.g., sky near the bottom, glass, complex indoor layouts).
- `SuppliedDepthEstimator` accepts an external depth map (`.npy`, 16-bit/float PNG/TIFF, JPEG/WEBP) normalized to `float32 [0.0, 1.0]` (`0.0 = far`, `1.0 = near`).
- `OptionalModelDepthAdapter` defines the hook for a future local pretrained monocular depth model (ONNX Runtime, CoreML, MLX, or PyTorch MPS) without downloading weights automatically.

## Known limitations

- Depth-aware parallax is a 2.5D image-warping effect, not generative AI video synthesis.
- Large camera displacements expose background regions that cannot be hallucinated accurately; `soft_fill` and `inpaint` soften seams rather than generating new semantic detail.
- Classical heuristic depth can misorder foreground/background objects in cluttered scenes.
- Frame rendering/encoding to MP4 is planned for the next milestone (`engine.rendering`).

## Repository layout

```text
engine/
  api/            FastAPI routes and schemas
  core/           Exceptions, image validation, and memory-safe loading
  depth/          Depth protocol, normalization, loader, and estimators
  motion/         Optical flow, motion planning, and depth-aware parallax
  interpolation/  Frame interpolation (planned)
  rendering/      Video composition and rendering (planned)
tests/
docs/
```

## License

No license has been added yet. Until a license is chosen, do not assume that the repository is open for reuse or redistribution.
