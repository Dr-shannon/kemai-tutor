from fastapi.testclient import TestClient

from kemai_tutor.config import Settings
from kemai_tutor.main import create_app


def test_api_supports_upload_question_practice_and_errors(settings: Settings) -> None:
    application = create_app(settings)
    with TestClient(application) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok", "service": "kemai-tutor"}
        assert health.headers["X-Request-ID"]

        page = client.get("/demo")
        assert page.status_code == 200
        assert "课脉" in page.text
        assert "/api/v1/chat" in page.text

        documents = client.get("/api/v1/documents")
        assert documents.status_code == 200
        assert len(documents.json()) == 1

        uploaded = client.post(
            "/api/v1/documents/upload",
            files={
                "file": (
                    "补充讲义.md",
                    "# 集合\n集合会自动去除重复元素。".encode(),
                    "text/markdown",
                )
            },
            data={"title": "集合补充"},
        )
        assert uploaded.status_code == 201
        assert uploaded.json()["created"] is True
        assert uploaded.json()["document"]["chunk_count"] == 1

        answer = client.post(
            "/api/v1/chat",
            json={
                "student_id": "api-student",
                "session_id": "api-test",
                "message": "集合会保留重复元素吗",
            },
        )
        assert answer.status_code == 200
        payload = answer.json()
        assert payload["tool_trace"][0]["name"] == "search_course_materials"
        assert payload["citations"][0]["heading"] == "集合"
        assert "去除重复元素" in payload["answer"]

        practice = client.post(
            "/api/v1/chat",
            json={"student_id": "api-student", "session_id": "api-test", "message": "我想练循环"},
        )
        assert practice.status_code == 200
        assert practice.json()["tool_trace"][0]["name"] == "start_practice"

        graded = client.post(
            "/api/v1/chat",
            json={"student_id": "api-student", "session_id": "api-test", "message": "答案是 B"},
        )
        assert graded.status_code == 200
        assert "回答正确" in graded.json()["answer"]

        progress = client.get("/api/v1/students/api-student/progress")
        assert progress.status_code == 200
        assert progress.json()["masteries"][0]["topic"] == "循环"

        practices = client.get("/api/v1/students/api-student/practices")
        assert practices.status_code == 200
        assert practices.json()[0]["status"] == "answered"

        invalid = client.post("/api/v1/chat", json={"student_id": "bad id", "message": ""})
        assert invalid.status_code == 422
        assert invalid.json()["error"]["code"] == "VALIDATION_ERROR"

        missing = client.get("/api/v1/documents/not-found")
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "DOCUMENT_NOT_FOUND"


def test_api_rejects_unsupported_upload_type(settings: Settings) -> None:
    application = create_app(settings)
    with TestClient(application) as client:
        response = client.post(
            "/api/v1/documents/upload",
            files={"file": ("bad.exe", b"abc", "application/octet-stream")},
        )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "DOCUMENT_PARSE_FAILED"
