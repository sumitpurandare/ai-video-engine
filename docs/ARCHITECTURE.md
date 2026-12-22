# Architecture

## Layer boundaries

1. **API:** validates external requests and returns job/resource information.
2. **Core:** shared configuration, typed contracts, pipeline orchestration.
3. **Motion:** optical flow, motion planning, warping, depth-aware effects.
4. **Interpolation:** frame interpolation algorithms and model adapters.
5. **Generation adapters:** optional local or remote generative models. These must be isolated behind interfaces.
6. **Rendering:** frame composition, encoding, output validation, metadata.

## Execution modes

- **Local:** run CPU-friendly processing and development workflows on a laptop.
- **Remote inference:** submit heavy model inference to a separately managed GPU worker.
- **Hybrid:** orchestrate locally while routing selected model tasks to a remote worker.

## Design constraints

- API handlers must not contain image-processing algorithms.
- Algorithms must be independently testable.
- Model downloads and weights must never be required for importing the base package.
- Long-running generation must move to background jobs before public multi-user deployment.
- Report actual model/device/runtime capabilities; do not promise unsupported work.
