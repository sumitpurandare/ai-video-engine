from fastapi.testclient import TestClient

from engine.api.main import app

client = TestClient(app)


def test_health_endpoint_returns_service_information() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["service"] == "ai-video-engine"
    assert response.json()["version"] == "0.1.0"


def test_capabilities_are_honest_about_implemented_and_unimplemented_features() -> None:
    response = client.get("/capabilities")

    assert response.status_code == 200
    data = response.json()
    assert data["optical_flow"] is True
    assert data["depth_estimation_classical"] is True
    assert data["depth_estimation_neural"] is False
    assert data["parallax"] is True
    assert data["image_to_video"] is False
    assert data["text_to_video"] is False
    assert data["frame_interpolation"] is False
    assert data["video_rendering"] is False
    assert "not implemented" in data["message"].lower()
