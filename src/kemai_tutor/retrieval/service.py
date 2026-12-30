"""课程知识库服务：解析、切片、向量化和 Top-K 检索。"""

from __future__ import annotations

import hashlib
import math
import uuid
from dataclasses import asdict, dataclass
from typing import Any

from sqlalchemy import select, text

from kemai_tutor.config import Settings
from kemai_tutor.knowledge.chunker import MarkdownChunker
from kemai_tutor.knowledge.parsing import parse_document
from kemai_tutor.llm.embeddings import EmbeddingProvider
from kemai_tutor.storage.database import Database
from kemai_tutor.storage.models import Chunk, Document, utc_now


class KnowledgeError(RuntimeError):
    """知识库操作失败，携带稳定的错误代码。"""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True, slots=True)
class DocumentInfo:
    id: str
    title: str
    filename: str
    source_type: str
    status: str
    chunk_count: int
    embedding_provider: str


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    chunk_id: str
    document_id: str
    document_title: str
    content: str
    heading: str
    start_char: int
    end_char: int
    score: float

    def to_tool_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["score"] = round(self.score, 4)
        return payload


class KnowledgeService:
    def __init__(
        self, database: Database, embeddings: EmbeddingProvider, settings: Settings
    ) -> None:
        self.database = database
        self.embeddings = embeddings
        self.settings = settings
        self.chunker = MarkdownChunker(
            max_chars=settings.chunk_size,
            overlap=settings.chunk_overlap,
        )

    def ingest_file(
        self,
        filename: str,
        data: bytes,
        *,
        title: str | None = None,
    ) -> tuple[DocumentInfo, bool]:
        parsed = parse_document(filename, data, title=title)
        return self.ingest_text(
            title=parsed.title,
            content=parsed.text,
            filename=parsed.filename,
            source_type=parsed.source_type,
        )

    def ingest_text(
        self,
        *,
        title: str,
        content: str,
        filename: str = "inline.md",
        source_type: str = "markdown",
    ) -> tuple[DocumentInfo, bool]:
        cleaned_title = title.strip()
        if not cleaned_title:
            raise KnowledgeError("INVALID_DOCUMENT", "课程资料标题不能为空")
        if not content.strip():
            raise KnowledgeError("INVALID_DOCUMENT", "课程资料内容不能为空")

        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        with self.database.session_factory() as session:
            existing = session.scalar(select(Document).where(Document.content_hash == content_hash))
            if existing is not None:
                return self._to_info(existing), False

            document_id = str(uuid.uuid4())
            chunker = MarkdownChunker(
                max_chars=self.settings.chunk_size,
                overlap=self.settings.chunk_overlap,
                default_heading=cleaned_title,
            )
            text_chunks = chunker.chunk(document_id, content)
            if not text_chunks:
                raise KnowledgeError("EMPTY_DOCUMENT", "文档切片后没有可索引的内容")
            embedding_inputs = [f"{chunk.heading_text}\n{chunk.content}" for chunk in text_chunks]
            try:
                vectors = self.embeddings.embed_documents(embedding_inputs)
            except Exception as exc:
                raise KnowledgeError(
                    "EMBEDDING_FAILED", "向量化失败，请检查 Embedding 配置"
                ) from exc
            if len(vectors) != len(text_chunks):
                raise KnowledgeError("EMBEDDING_FAILED", "向量数量与文档切片数量不一致")

            now = utc_now()
            document = Document(
                id=document_id,
                title=cleaned_title,
                filename=filename,
                source_type=source_type,
                content_hash=content_hash,
                raw_content=content,
                status="indexed",
                chunk_count=len(text_chunks),
                embedding_provider=self.embeddings.name,
                created_at=now,
                indexed_at=now,
            )
            session.add(document)
            for order, (chunk, vector) in enumerate(zip(text_chunks, vectors, strict=True)):
                session.add(
                    Chunk(
                        id=chunk.chunk_id,
                        document_id=document_id,
                        chunk_index=order,
                        content=chunk.content,
                        heading_path=list(chunk.heading_path),
                        start_char=chunk.start_char,
                        end_char=chunk.end_char,
                        embedding=vector,
                    )
                )
            session.commit()
            return self._to_info(document), True

    def reindex_all(self) -> int:
        """切片参数或模型改变后重建全部索引；返回重建文档数量。"""

        with self.database.session_factory() as session:
            documents = list(session.scalars(select(Document).order_by(Document.created_at)))
            sources = [
                (doc.title, doc.filename, doc.source_type, doc.raw_content) for doc in documents
            ]
            for document in documents:
                session.delete(document)
            session.commit()
        for title, filename, source_type, content in sources:
            self.ingest_text(
                title=title, content=content, filename=filename, source_type=source_type
            )
        return len(sources)

    def list_documents(self) -> list[DocumentInfo]:
        with self.database.session_factory() as session:
            documents = session.scalars(select(Document).order_by(Document.created_at.desc())).all()
            return [self._to_info(document) for document in documents]

    def get_document(self, document_id: str) -> DocumentInfo:
        with self.database.session_factory() as session:
            document = session.get(Document, document_id)
            if document is None:
                raise KnowledgeError("DOCUMENT_NOT_FOUND", "没有找到这份课程资料")
            return self._to_info(document)

    def delete_document(self, document_id: str) -> None:
        with self.database.session_factory() as session:
            document = session.get(Document, document_id)
            if document is None:
                raise KnowledgeError("DOCUMENT_NOT_FOUND", "没有找到这份课程资料")
            session.delete(document)
            session.commit()

    def search(self, query: str, *, top_k: int | None = None) -> list[RetrievedChunk]:
        cleaned_query = query.strip()
        if not cleaned_query:
            return []
        limit = min(max(top_k or self.settings.retrieval_top_k, 1), 10)
        try:
            query_vector = self.embeddings.embed_query(cleaned_query)
        except Exception as exc:
            raise KnowledgeError(
                "EMBEDDING_FAILED", "问题向量化失败，请检查 Embedding 配置"
            ) from exc

        if self.database.engine.dialect.name == "postgresql":
            results = self._search_postgres(query_vector, limit)
        else:
            results = self._search_portable(query_vector, limit)
        return [item for item in results if item.score >= self.settings.retrieval_min_score]

    def _search_portable(self, query_vector: list[float], limit: int) -> list[RetrievedChunk]:
        with self.database.session_factory() as session:
            rows = session.execute(
                select(Chunk, Document.title)
                .join(Document, Document.id == Chunk.document_id)
                .where(Document.status == "indexed")
            ).all()
            results = [
                self._to_retrieved(chunk, title, _cosine_similarity(query_vector, chunk.embedding))
                for chunk, title in rows
            ]
        results.sort(key=lambda item: item.score, reverse=True)
        return results[:limit]

    def _search_postgres(self, query_vector: list[float], limit: int) -> list[RetrievedChunk]:
        vector_literal = "[" + ",".join(f"{number:.9f}" for number in query_vector) + "]"
        statement = text(
            """
            SELECT c.id AS chunk_id, c.document_id, d.title AS document_title, c.content,
                   c.heading_path, c.start_char, c.end_char,
                   1 - (c.embedding <=> CAST(:query_vector AS vector)) AS score
            FROM chunks AS c
            JOIN documents AS d ON d.id = c.document_id
            WHERE d.status = 'indexed'
            ORDER BY c.embedding <=> CAST(:query_vector AS vector)
            LIMIT :limit
            """
        )
        with self.database.engine.connect() as connection:
            rows = connection.execute(
                statement, {"query_vector": vector_literal, "limit": limit}
            ).mappings()
            return [
                RetrievedChunk(
                    chunk_id=row["chunk_id"],
                    document_id=row["document_id"],
                    document_title=row["document_title"],
                    content=row["content"],
                    heading=_display_heading(row["heading_path"], row["document_title"]),
                    start_char=row["start_char"],
                    end_char=row["end_char"],
                    score=float(row["score"]),
                )
                for row in rows
            ]

    @staticmethod
    def _to_retrieved(chunk: Chunk, document_title: str, score: float) -> RetrievedChunk:
        return RetrievedChunk(
            chunk_id=chunk.id,
            document_id=chunk.document_id,
            document_title=document_title,
            content=chunk.content,
            heading=_display_heading(chunk.heading_path, document_title),
            start_char=chunk.start_char,
            end_char=chunk.end_char,
            score=score,
        )

    @staticmethod
    def _to_info(document: Document) -> DocumentInfo:
        return DocumentInfo(
            id=document.id,
            title=document.title,
            filename=document.filename,
            source_type=document.source_type,
            status=document.status,
            chunk_count=document.chunk_count,
            embedding_provider=document.embedding_provider,
        )


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise KnowledgeError("EMBEDDING_DIMENSION_MISMATCH", "问题与资料库的向量维度不一致")
    numerator = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return numerator / (left_norm * right_norm)


def _display_heading(path: list[str] | tuple[str, ...], document_title: str) -> str:
    parts = list(path)
    if parts and parts[0] == document_title:
        parts = parts[1:]
    return " / ".join(parts) or document_title
