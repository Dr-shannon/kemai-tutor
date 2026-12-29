from fastapi.testclient import TestClient

from kemai_tutor.main import app


def test_health_check() -> None:
    response = TestClient(app).get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "kemai-tutor"}
