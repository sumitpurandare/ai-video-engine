# AI Video Engine — Architectural Overview

This document describes the current architecture and the intended extension points of the AI Video Engine. It includes the high-level design (HLD) and low-level design (LLD).

> **Implementation boundary:** the local depth-to-parallax-to-rendering components are implemented. Depth Anything V2 inference has been exercised locally on Apple MPS. The ComfyUI HTTP adapter is implemented, but a real ComfyUI workflow has not yet been verified end to end. The full orchestrated pipeline and generative video inference remain future integration work.

## 1. High-Level Design (HLD)

The platform has two distinct processing paths:

- **Local 2.5D path:** turns a still image into a camera-motion video using depth estimation, parallax, optional interpolation, and FFmpeg.
- **Generative provider path:** delegates actual image-to-video or text-to-video synthesis to an external provider such as a separately hosted ComfyUI server.

### System context

```mermaid
flowchart LR
    U[User / Client] --> I[CLI / Python SDK / REST API]
    I --> P[Video Engine]
    P --> L[Local 2.5D Pipeline]
    P <--> G[Pluggable Generative Provider]
    L --> O[MP4 + depth map + optional frames]
    G --> O
    subgraph Local 2.5D Pipeline
      V[Input validation & media I/O] --> D[Depth estimation]
      D --> M[Motion planning]
      M --> R[2.5D parallax frames]
      R --> F[Optional frame interpolation]
      F --> E[FFmpeg rendering]
    end
    subgraph Depth backends
      C[Classical heuristic]
      N[Depth Anything V2]
    end
    D --- C
    D --- N
    G --- CU[ComfyUI adapter]
    CU -. future providers .-> X[Other local / hosted models]
```

### HLD responsibilities

| Layer | Responsibility | Current implementation |
|---|---|---|
| Interface | CLI, Python API, FastAPI | FastAPI and Python examples exist; unified pipeline entry point is future work |
| Input/media | Decode, validate, normalize images | Implemented in `engine.core` |
| Depth | Produce normalized depth map | Classical and optional Depth Anything V2 |
| Motion | Define camera poses and eased keyframes | Implemented in `engine.motion` |
| Frame generation | Warp image using depth and camera pose | Implemented 2.5D parallax |
| Interpolation | Increase frame rate between frames | OpenCV optical-flow midpoint baseline |
| Rendering | Encode RGB frame stream to MP4 | Streaming FFmpeg H.264 renderer |
| Provider integration | Connect generative workflows | Provider contract and ComfyUI adapter |
| Shared concerns | Configuration, errors, logs, artifacts | Distributed across modules; orchestration/config consolidation remains future work |

## 2. Low-Level Design (LLD)

### Component view

```mermaid
flowchart TB
    subgraph Interface_Layer[Interface layer]
      CLI[CLI / examples]
      API[FastAPI]
      SDK[Python callers]
    end

    subgraph Orchestration[Pipeline orchestration — integration target]
      REQ[Validated generation request]
      DEPTH[Depth estimator protocol]
      PLAN[Motion planner protocol]
      PARA[Parallax frame generator]
      INTERP[Frame interpolator protocol]
      RENDER[Video renderer]
      REQ --> DEPTH --> PLAN --> PARA --> INTERP --> RENDER
    end

    subgraph Implementations[Concrete implementations]
      CLASSICAL[ClassicalDepthEstimator]
      DAv2[DepthAnythingV2Estimator]
      KEY[KeyframeMotionPlanner]
      FLOW[FlowGuidedMotionPlanner]
      CV[OpenCVFrameInterpolator]
      FFMPEG[FFmpegVideoRenderer]
      COMFY[ComfyUIVideoGenerator]
    end

    CLI --> REQ
    API --> REQ
    SDK --> REQ
    DEPTH -. implemented backends .-> CLASSICAL
    DEPTH -. optional learned backend .-> DAv2
    PLAN -.-> KEY
    PLAN -.-> FLOW
    INTERP -.-> CV
    RENDER -.-> FFMPEG
    REQ -. separate generative task .-> COMFY
```

### Module map

| Module | Key responsibility |
|---|---|
| `engine/core` | Image loading, validation, media contracts, shared errors |
| `engine/depth` | Depth estimator contract, normalization, classical and Depth Anything V2 implementations, factory |
| `engine/motion` | Optical flow, camera pose/keyframes, motion planners, parallax generation |
| `engine/interpolation` | Frame interpolation protocol and OpenCV optical-flow implementation |
| `engine/rendering` | Streaming FFmpeg H.264 rendering |
| `engine/video_generation` | Provider-neutral request/result/protocol and ComfyUI adapter |
| `engine/api` | FastAPI health and capability endpoints |
| `examples` | Example image-to-video rendering entry point |
| `tests` | Unit and contract tests |

### Main local rendering sequence

```mermaid
sequenceDiagram
    actor User
    participant CLI as CLI / Example
    participant Media as Media loader
    participant Depth as Depth estimator
    participant Motion as Motion planner
    participant Parallax as Parallax generator
    participant Interp as Frame interpolator
    participant FFmpeg as FFmpeg renderer

    User->>CLI: image + options
    CLI->>Media: load and validate image
    Media-->>CLI: RGB image + metadata
    CLI->>Depth: estimate(image)
    Depth-->>CLI: normalized depth map [0,1]
    CLI->>Motion: plan(duration, fps, dimensions, keyframes)
    Motion-->>CLI: lazy motion samples
    CLI->>Parallax: generate frames(image, depth, plan)
    Parallax-->>Interp: lazy RGB frame stream
    opt 2x interpolation enabled
      Interp-->>FFmpeg: interpolated RGB frames
    end
    FFmpeg->>FFmpeg: stream frames to encoder
    FFmpeg-->>User: MP4 artifact
```

### Key data contracts

- **Image:** RGB NumPy array, normally `uint8`, with validated dimensions and channels.
- **Depth map:** `float32` array normalized to `[0.0, 1.0]`; the engine convention is `0 = far`, `1 = near`.
- **Motion plan:** camera-pose samples over time, including pan and zoom, generated lazily where supported.
- **Frame stream:** RGB `uint8` arrays with a consistent shape; generators avoid retaining the complete sequence.
- **Video generation request:** task, prompt, optional RGB image, output path, duration, FPS, dimensions, seed, and metadata.
- **Video generation result:** local video path, backend, task, duration/FPS, and provider metadata.

## 3. Runtime and deployment view

```mermaid
flowchart LR
    subgraph Developer_Machine[Developer machine — macOS / Apple Silicon]
      APP[AI Video Engine]
      PY[Python environment]
      MODEL[Optional local Depth Anything V2 weights]
      FFM[FFmpeg]
      APP --> PY
      APP --> MODEL
      APP --> FFM
      OUT[Local output artifacts]
      APP --> OUT
    end
    subgraph Optional_Remote_GPU[Optional remote GPU host]
      SERVER[ComfyUI server]
      WEIGHTS[User-managed video model + workflow]
      SERVER --> WEIGHTS
    end
    APP -. HTTP workflow request / artifact retrieval .-> SERVER
```

The local client can use Apple MPS for neural depth estimation when available, with CPU as a fallback. The ComfyUI server may run on a separate GPU machine. Model weights and workflows are user-managed; this repository does not download them automatically.

## 4. Design principles and constraints

1. **Local-first:** the classical depth and 2.5D rendering path does not require a hosted AI provider.
2. **Pluggable algorithms:** protocols separate depth estimation, motion planning, interpolation, rendering, and generative providers.
3. **Lazy and memory-conscious processing:** frame streams are generated and encoded incrementally.
4. **Honest capability reporting:** a provider adapter is not treated as proof of successful model inference.
5. **Explicit model management:** checkpoints are stored locally by the developer and are not committed to the repository.
6. **Security boundary:** keep ComfyUI on a trusted network; the current adapter does not provide authentication or TLS termination.
7. **Clear distinction:** depth-based parallax is a 2.5D camera-warp effect, not independent object animation or generative video synthesis.

## 5. Current status and next integration milestone

| Capability | Status |
|---|---|
| Image loading and validation | Implemented |
| Classical depth estimation | Implemented |
| Depth Anything V2 adapter | Implemented; local MPS inference verified |
| Motion planning | Implemented |
| 2.5D parallax generation | Implemented |
| OpenCV optical-flow interpolation | Implemented |
| Streaming FFmpeg H.264 rendering | Implemented |
| Provider-neutral video-generation contract | Implemented |
| ComfyUI HTTP adapter | Implemented; live workflow not yet verified |
| Single-command orchestrated local pipeline | Planned integration |
| Verified generative image-to-video / text-to-video | Not yet available |

The next engineering milestone is to orchestrate the existing local components behind one supported command/API path that accepts an image and produces an MP4, with configurable depth backend, motion, and optional interpolation.
