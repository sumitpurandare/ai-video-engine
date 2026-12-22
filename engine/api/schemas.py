"""Typed response schemas for the HTTP API."""

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str


class CapabilitiesResponse(BaseModel):
    image_to_video: bool
    text_to_video: bool
    optical_flow: bool
    depth_estimation_classical: bool = False
    depth_estimation_neural: bool = False
    parallax: bool
    frame_interpolation: bool
    video_rendering: bool
    message: str
