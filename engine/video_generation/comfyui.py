"""ComfyUI HTTP adapter for workflows exported in API format.

The adapter does not bundle models or workflows. Users provide a ComfyUI API
workflow JSON and explicit node/input mappings for prompt and image inputs.
"""
from __future__ import annotations

import json
import mimetypes
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urljoin
from urllib.request import Request, urlopen

from engine.video_generation.base import (
    VideoGenerationRequest,
    VideoGenerationResult,
)


class ComfyUIError(RuntimeError):
    """Raised when ComfyUI rejects a request or fails to produce an artifact."""


class ComfyUIVideoGenerator:
    """Generate video using a running ComfyUI server and an API-format workflow.

    Node mappings refer to node IDs in the exported API workflow, not the
    visual workflow JSON. The workflow should save its video to an output node
    whose history entry exposes a `videos`, `gifs`, or `images` artifact.
    """

    name = "comfyui"

    def __init__(
        self,
        base_url: str,
        workflow_path: str | Path,
        *,
        prompt_node_id: str | None = None,
        prompt_input: str = "text",
        image_node_id: str | None = None,
        image_input: str = "image",
        timeout_seconds: float = 30.0,
        poll_interval_seconds: float = 2.0,
        max_wait_seconds: float = 900.0,
    ) -> None:
        self.base_url = base_url.rstrip("/") + "/"
        self.workflow_path = Path(workflow_path)
        self.prompt_node_id = prompt_node_id
        self.prompt_input = prompt_input
        self.image_node_id = image_node_id
        self.image_input = image_input
        self.timeout_seconds = timeout_seconds
        self.poll_interval_seconds = poll_interval_seconds
        self.max_wait_seconds = max_wait_seconds
        if timeout_seconds <= 0 or poll_interval_seconds <= 0 or max_wait_seconds <= 0:
            raise ValueError("ComfyUI timeouts and polling interval must be positive.")

    def generate(self, request: VideoGenerationRequest) -> VideoGenerationResult:
        if request.task not in ("image-to-video", "text-to-video"):
            raise ComfyUIError(f"Unsupported task: {request.task}")
        workflow = self._load_workflow()
        if self.prompt_node_id:
            self._set_node_input(
                workflow, self.prompt_node_id, self.prompt_input, request.prompt
            )
        elif request.prompt:
            raise ComfyUIError("Configure prompt_node_id for this workflow.")

        if request.task == "image-to-video":
            if not self.image_node_id:
                raise ComfyUIError("Configure image_node_id for image-to-video.")
            image_path = self._write_request_image(request)
            try:
                uploaded_name = self._upload_image(image_path)
            finally:
                image_path.unlink(missing_ok=True)
            self._set_node_input(
                workflow, self.image_node_id, self.image_input, uploaded_name
            )
        elif self.image_node_id and request.image is not None:
            raise ComfyUIError("Text-to-video request unexpectedly contains an image.")

        client_id = str(uuid.uuid4())
        queued = self._json_request(
            "POST",
            "prompt",
            {"prompt": workflow, "client_id": client_id},
        )
        prompt_id = queued.get("prompt_id")
        if not prompt_id:
            raise ComfyUIError(f"ComfyUI did not return prompt_id: {queued!r}")

        history = self._wait_for_result(str(prompt_id))
        artifact = self._find_video_artifact(history)
        output_path = request.output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self._download_artifact(artifact, output_path)
        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise ComfyUIError("ComfyUI returned an empty video artifact.")
        return VideoGenerationResult(
            video_path=output_path,
            backend=self.name,
            task=request.task,
            duration_seconds=request.duration_seconds,
            fps=float(request.fps),
            metadata={"prompt_id": str(prompt_id), "provider": "ComfyUI"},
        )

    def _load_workflow(self) -> dict[str, Any]:
        try:
            workflow = json.loads(self.workflow_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ComfyUIError(f"Unable to load ComfyUI workflow: {exc}") from exc
        if not isinstance(workflow, dict) or not workflow:
            raise ComfyUIError("ComfyUI workflow must be a non-empty API prompt object.")
        return workflow

    @staticmethod
    def _set_node_input(
        workflow: dict[str, Any], node_id: str, input_name: str, value: Any
    ) -> None:
        node = workflow.get(str(node_id))
        if not isinstance(node, dict) or not isinstance(node.get("inputs"), dict):
            raise ComfyUIError(f"Workflow node {node_id!r} or its inputs were not found.")
        if input_name not in node["inputs"]:
            raise ComfyUIError(
                f"Input {input_name!r} was not found on workflow node {node_id!r}."
            )
        node["inputs"][input_name] = value

    @staticmethod
    def _write_request_image(request: VideoGenerationRequest) -> Path:
        # Use Pillow only for encoding the already-validated RGB ndarray.
        from PIL import Image

        path = request.output_path.with_name(
            f".{request.output_path.stem}-input.png"
        )
        Image.fromarray(request.image, mode="RGB").save(path, format="PNG")
        return path

    def _upload_image(self, image_path: Path) -> str:
        boundary = f"----ai-video-engine-{uuid.uuid4().hex}"
        filename = image_path.name
        mime_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
        image_bytes = image_path.read_bytes()
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="image"; filename="{filename}"\r\n'
            f"Content-Type: {mime_type}\r\n\r\n"
        ).encode() + image_bytes + (
            f"\r\n--{boundary}\r\n"
            'Content-Disposition: form-data; name="type"\r\n\r\ninput'
            f"\r\n--{boundary}--\r\n"
        ).encode()
        response = self._request(
            "POST", "upload/image", body,
            {"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        try:
            payload = json.loads(response)
            name = payload.get("name")
            if not name:
                raise ValueError("missing uploaded image name")
            return str(name)
        except (json.JSONDecodeError, ValueError) as exc:
            raise ComfyUIError(f"Invalid ComfyUI image-upload response: {exc}") from exc

    def _wait_for_result(self, prompt_id: str) -> dict[str, Any]:
        deadline = time.monotonic() + self.max_wait_seconds
        while time.monotonic() < deadline:
            history = self._json_request("GET", f"history/{prompt_id}")
            entry = history.get(prompt_id)
            if entry:
                status = entry.get("status", {})
                if status.get("status_str") == "error" or status.get("completed") is False:
                    if status.get("status_str") == "error":
                        raise ComfyUIError(f"ComfyUI workflow failed: {status!r}")
                outputs = entry.get("outputs", {})
                if outputs:
                    return entry
            time.sleep(self.poll_interval_seconds)
        raise ComfyUIError(
            f"Timed out waiting for ComfyUI prompt {prompt_id} "
            f"after {self.max_wait_seconds:g} seconds."
        )

    @staticmethod
    def _find_video_artifact(history_entry: dict[str, Any]) -> dict[str, str]:
        outputs = history_entry.get("outputs", {})
        for node_output in outputs.values():
            if not isinstance(node_output, dict):
                continue
            for key in ("videos", "gifs"):
                items = node_output.get(key, [])
                for item in items:
                    if isinstance(item, dict) and item.get("filename"):
                        return {
                            "filename": str(item["filename"]),
                            "subfolder": str(item.get("subfolder", "")),
                            "type": str(item.get("type", "output")),
                        }
        raise ComfyUIError(
            "Workflow completed but no downloadable media artifact was found. "
            "Configure a video-saving output node in the API workflow."
        )

    def _download_artifact(self, artifact: dict[str, str], output_path: Path) -> None:
        query = urlencode(artifact)
        data = self._request("GET", f"view?{query}")
        output_path.write_bytes(data)

    def _json_request(
        self, method: str, path: str, payload: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        body = json.dumps(payload).encode() if payload is not None else None
        raw = self._request(
            method, path, body,
            {"Content-Type": "application/json"} if body is not None else None,
        )
        try:
            result = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ComfyUIError(f"ComfyUI returned invalid JSON for {path}.") from exc
        if not isinstance(result, dict):
            raise ComfyUIError(f"ComfyUI returned an unexpected response for {path}.")
        if "error" in result and method == "POST":
            raise ComfyUIError(f"ComfyUI rejected workflow: {result['error']!r}")
        return result

    def _request(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> bytes:
        url = urljoin(self.base_url, path)
        request = Request(url, data=body, headers=headers or {}, method=method)
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:
                return response.read()
        except (HTTPError, URLError, TimeoutError) as exc:
            raise ComfyUIError(f"ComfyUI request {method} {url} failed: {exc}") from exc
