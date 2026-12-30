"""文档、聊天与学习进度的 REST 接口。"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, File, Form, Request, Response, UploadFile, status
from sqlalchemy import select

from kemai_tutor.api.schemas import (
    ChatRequest,
    ChatResponse,
    DocumentResponse,
    DocumentTextCreate,
    DocumentUploadResponse,
    PracticeHistoryResponse,
    ProgressResponse,
    ReindexResponse,
    StudentCreate,
    StudentResponse,
)
from kemai_tutor.container import AppServices
from kemai_tutor.knowledge.parsing import DocumentParseError
from kemai_tutor.storage.models import Student


class APIError(Exception):
    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


def services_from(request: Request) -> AppServices:
    return request.app.state.services


def build_router(prefix: str) -> APIRouter:
    router = APIRouter(prefix=prefix)

    @router.post("/documents/text", response_model=DocumentUploadResponse, status_code=201)
    def import_text(payload: DocumentTextCreate, request: Request) -> DocumentUploadResponse:
        services = services_from(request)
        info, created = services.knowledge.ingest_text(
            title=payload.title,
            content=payload.content,
            filename=payload.filename,
        )
        return DocumentUploadResponse(
            created=created, document=DocumentResponse.model_validate(info)
        )

    @router.post("/documents/upload", response_model=DocumentUploadResponse, status_code=201)
    def upload_document(
        request: Request,
        file: Annotated[UploadFile, File()],
        title: Annotated[str | None, Form()] = None,
    ) -> DocumentUploadResponse:
        services = services_from(request)
        data = file.file.read(services.settings.max_upload_bytes + 1)
        if len(data) > services.settings.max_upload_bytes:
            raise APIError(413, "FILE_TOO_LARGE", "文件超过上传大小限制")
        if not data:
            raise APIError(400, "EMPTY_FILE", "上传的文件为空")
        try:
            info, created = services.knowledge.ingest_file(
                file.filename or "course.md", data, title=title
            )
        except DocumentParseError as exc:
            raise APIError(400, "DOCUMENT_PARSE_FAILED", str(exc)) from exc
        return DocumentUploadResponse(
            created=created, document=DocumentResponse.model_validate(info)
        )

    @router.get("/documents", response_model=list[DocumentResponse])
    def list_documents(request: Request) -> list[DocumentResponse]:
        return [
            DocumentResponse.model_validate(item)
            for item in services_from(request).knowledge.list_documents()
        ]

    @router.post("/documents/reindex", response_model=ReindexResponse)
    def reindex_documents(request: Request) -> ReindexResponse:
        count = services_from(request).knowledge.reindex_all()
        return ReindexResponse(reindexed_documents=count)

    @router.get("/documents/{document_id}", response_model=DocumentResponse)
    def get_document(document_id: str, request: Request) -> DocumentResponse:
        info = services_from(request).knowledge.get_document(document_id)
        return DocumentResponse.model_validate(info)

    @router.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
    def delete_document(document_id: str, request: Request) -> Response:
        services_from(request).knowledge.delete_document(document_id)
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @router.post("/chat", response_model=ChatResponse)
    def chat(payload: ChatRequest, request: Request) -> ChatResponse:
        reply = services_from(request).agent.chat(
            payload.student_id, payload.session_id, payload.message
        )
        return ChatResponse.model_validate(reply, from_attributes=True)

    @router.post("/students", response_model=StudentResponse, status_code=201)
    def create_student(payload: StudentCreate, request: Request) -> StudentResponse:
        services = services_from(request)
        services.learning.ensure_student(payload.student_id, payload.display_name)
        with services.database.session_factory() as session:
            display_name = session.scalar(
                select(Student.display_name).where(Student.id == payload.student_id)
            )
        return StudentResponse(
            student_id=payload.student_id,
            display_name=display_name or payload.display_name,
            message="学生画像已就绪",
        )

    @router.get("/students/{student_id}/progress", response_model=ProgressResponse)
    def get_progress(student_id: str, request: Request) -> ProgressResponse:
        profile = services_from(request).learning.get_profile(student_id)
        return ProgressResponse.model_validate(profile)

    @router.get("/students/{student_id}/practices", response_model=list[PracticeHistoryResponse])
    def get_practices(student_id: str, request: Request) -> list[PracticeHistoryResponse]:
        history = services_from(request).learning.practice_history(student_id)
        return [PracticeHistoryResponse.model_validate(item) for item in history]

    return router
