"""接口请求与响应的数据契约。"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class DocumentTextCreate(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=1_000_000)
    filename: str = Field(default="inline.md", max_length=255)


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    title: str
    filename: str
    source_type: str
    status: str
    chunk_count: int
    embedding_provider: str


class DocumentUploadResponse(BaseModel):
    created: bool
    document: DocumentResponse


class ReindexResponse(BaseModel):
    reindexed_documents: int


class ChatRequest(BaseModel):
    student_id: str = Field(default="demo-student", pattern=r"^[A-Za-z0-9_-]{1,64}$")
    session_id: str = Field(default="default", min_length=1, max_length=80)
    message: str = Field(min_length=1, max_length=2000)


class CitationResponse(BaseModel):
    chunk_id: str
    document_id: str
    document_title: str
    heading: str
    content: str
    start_char: int
    end_char: int
    score: float


class ToolTraceResponse(BaseModel):
    name: str
    arguments: dict[str, Any]
    ok: bool
    duration_ms: float


class ChatResponse(BaseModel):
    student_id: str
    session_id: str
    answer: str
    citations: list[CitationResponse]
    tool_trace: list[ToolTraceResponse]


class StudentCreate(BaseModel):
    student_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    display_name: str = Field(min_length=1, max_length=100)


class StudentResponse(BaseModel):
    student_id: str
    display_name: str
    message: str


class MasteryResponse(BaseModel):
    topic: str
    score: float
    attempts: int
    correct: int


class AttemptResponse(BaseModel):
    practice_id: str
    topic: str
    is_correct: bool
    answer: str
    created_at: str


class ProgressResponse(BaseModel):
    student_id: str
    masteries: list[MasteryResponse]
    weakest_topic: str | None
    recent_attempts: list[AttemptResponse]


class PracticeHistoryResponse(BaseModel):
    practice_id: str
    topic: str
    difficulty: str
    question: str
    options: list[str]
    status: str
    submitted_answer: str | None
    is_correct: bool | None
    feedback: str | None
    created_at: str
