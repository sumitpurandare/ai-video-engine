"""FastAPI application for the AI Video Engine foundation."""

from fastapi import FastAPI

from engine import __version__
from engine.api.schemas import CapabilitiesResponse, HealthResponse

app = FastAPI(
    title="AI Video Engine",
    description="Local-first AI video generation and motion-processing engine.",
    version=__version__,
)


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    """Return process health and version information."""
    return HealthResponse(status="healthy", service="ai-video-engine", version=__version__)


@app.get("/capabilities", response_model=CapabilitiesResponse, tags=["system"])
def capabilities() -> CapabilitiesResponse:
    """Report implemented capabilities without implying planned features are available."""
    return CapabilitiesResponse(
        image_to_video=False,
        text_to_video=False,
        optical_flow=True,
        depth_estimation_classical=True,
        depth_estimation_neural=False,
        parallax=True,
        frame_interpolation=False,
        video_rendering=True,
        message=(
            "Classical OpenCV optical flow, image validation/loading, motion planning, "
            "classical/supplied depth normalization, depth-aware 2.5D parallax, and "
            "streaming FFmpeg H.264 MP4 rendering are implemented. Neural monocular "
            "depth estimation, AI video generation, and frame interpolation are not "
            "implemented yet."
        ),
    )
