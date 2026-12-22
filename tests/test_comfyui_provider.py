"""Unit tests for the ComfyUI video-generation adapter."""
import json
from pathlib import Path

import numpy as np
import pytest

from engine.video_generation import VideoGenerationRequest
from engine.video_generation.comfyui import ComfyUIError, ComfyUIVideoGenerator


def _workflow_file(tmp_path: Path) -> Path:
    path = tmp_path / "workflow.json"
    path.write_text(
        json.dumps(
            {
                "1": {"class_type": "CLIPTextEncode", "inputs": {"text": "old"}},
                "2": {"class_type": "LoadImage", "inputs": {"image": "old.png"}},
            }
        ),
        encoding="utf-8",
    )
    return path


def test_workflow_inputs_are_configurable(tmp_path: Path) -> None:
    workflow = json.loads(_workflow_file(tmp_path).read_text())
    ComfyUIVideoGenerator._set_node_input(workflow, "1", "text", "new prompt")
    ComfyUIVideoGenerator._set_node_input(workflow, "2", "image", "input.png")
    assert workflow["1"]["inputs"]["text"] == "new prompt"
    assert workflow["2"]["inputs"]["image"] == "input.png"


def test_missing_workflow_node_fails_clearly() -> None:
    with pytest.raises(ComfyUIError, match="were not found"):
        ComfyUIVideoGenerator._set_node_input({}, "missing", "text", "prompt")


def test_missing_workflow_input_fails_clearly() -> None:
    workflow = {"1": {"inputs": {"caption": "old"}}}
    with pytest.raises(ComfyUIError, match="was not found"):
        ComfyUIVideoGenerator._set_node_input(workflow, "1", "text", "prompt")


def test_video_artifact_is_found_in_history() -> None:
    entry = {
        "outputs": {
            "9": {
                "gifs": [
                    {"filename": "clip.mp4", "subfolder": "", "type": "output"}
                ]
            }
        }
    }
    assert ComfyUIVideoGenerator._find_video_artifact(entry)["filename"] == "clip.mp4"


def test_missing_video_artifact_fails_clearly() -> None:
    with pytest.raises(ComfyUIError, match="no downloadable media artifact"):
        ComfyUIVideoGenerator._find_video_artifact({"outputs": {}})


def test_generator_requires_positive_timeouts(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        ComfyUIVideoGenerator(
            "http://127.0.0.1:8188", _workflow_file(tmp_path), max_wait_seconds=0
        )


def test_text_to_video_requires_configured_prompt_node(tmp_path: Path) -> None:
    generator = ComfyUIVideoGenerator(
        "http://127.0.0.1:8188", _workflow_file(tmp_path)
    )
    request = VideoGenerationRequest(
        task="text-to-video",
        prompt="A cinematic mountain landscape",
        output_path=tmp_path / "out.mp4",
    )
    with pytest.raises(ComfyUIError, match="Configure prompt_node_id"):
        generator.generate(request)


def test_comfyui_error_is_runtime_error() -> None:
    assert issubclass(ComfyUIError, RuntimeError)
