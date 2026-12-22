# AI Video Engine

A local-first, hybrid AI video-generation engine. The project starts with inspectable computer-vision primitives and a modular pipeline, then grows toward learned motion models and optional open-weight video-generation backends.

## Project principles

- **Local-first:** development and lightweight processing should run on a developer machine.
- **Composable:** algorithms, model adapters, orchestration, API, and rendering remain separate.
- **Honest capabilities:** endpoints report implemented features; planned AI generation is never presented as available.
- **Hybrid compute:** optional remote GPU workers can be added behind the same interfaces.
- **Commercially careful:** model weights, datasets, and dependencies must have reviewed licenses before commercial use.

## Current status

This is the initial foundation release. It provides a FastAPI service, capability reporting, project metadata, and CI scaffolding. It does **not** yet generate AI video.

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

## Planned development

1. Image loading, validation, and metadata.
2. Classical optical-flow utilities and motion-field inspection.
3. Depth-aware parallax with explicit limitations.
4. Frame interpolation adapter interface.
5. FFmpeg rendering pipeline.
6. Optional pretrained-model adapters and remote GPU worker.
7. Integration with the separate AI Video Creator application.

## Repository layout

```text
engine/
  api/          FastAPI routes and schemas
  core/         Configuration and pipeline contracts
  motion/       Motion estimation and planning
  interpolation/
  rendering/
tests/
docs/
experiments/
```

## License

No license has been added yet. Until a license is chosen, do not assume that the repository is open for reuse or redistribution.
