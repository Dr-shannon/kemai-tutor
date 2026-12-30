"""学习闭环服务。题目、答案、评分和掌握度都保存到数据库。"""

from __future__ import annotations

import re
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from kemai_tutor.llm.client import LLMClient
from kemai_tutor.retrieval.service import KnowledgeService
from kemai_tutor.storage.database import Database
from kemai_tutor.storage.models import Attempt, Mastery, PracticeSession, Student, utc_now

_STUDENT_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_DIFFICULTIES = {"basic", "intermediate", "advanced"}


class LearningError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True, slots=True)
class PracticeInfo:
    practice_id: str
    student_id: str
    topic: str
    difficulty: str
    question: str
    options: list[str]
    status: str
    sources: list[dict[str, Any]]

    def to_tool_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        return payload


@dataclass(frozen=True, slots=True)
class GradeResult:
    practice_id: str
    topic: str
    submitted_answer: str
    correct_answer: str
    is_correct: bool
    feedback: str
    score: float
    attempts: int
    correct: int

    def to_tool_dict(self) -> dict[str, Any]:
        return asdict(self)


class LearningService:
    def __init__(
        self,
        database: Database,
        knowledge: KnowledgeService,
        llm: LLMClient,
    ) -> None:
        self.database = database
        self.knowledge = knowledge
        self.llm = llm

    def ensure_student(self, student_id: str, display_name: str | None = None) -> None:
        if not _STUDENT_ID.fullmatch(student_id):
            raise LearningError("INVALID_STUDENT_ID", "学生编号只能包含字母、数字、下划线和连字符")
        with self.database.session_factory() as session:
            if session.get(Student, student_id) is None:
                session.add(
                    Student(
                        id=student_id,
                        display_name=(display_name or student_id).strip() or student_id,
                    )
                )
                session.commit()

    def get_profile(self, student_id: str) -> dict[str, Any]:
        self.ensure_student(student_id)
        with self.database.session_factory() as session:
            masteries = list(
                session.scalars(
                    select(Mastery)
                    .where(Mastery.student_id == student_id)
                    .order_by(Mastery.score, Mastery.topic)
                )
            )
            recent_attempts = list(
                session.execute(
                    select(Attempt, PracticeSession.topic)
                    .join(PracticeSession, PracticeSession.id == Attempt.practice_id)
                    .where(Attempt.student_id == student_id)
                    .order_by(Attempt.created_at.desc())
                    .limit(5)
                ).all()
            )
        mastery_items = [
            {
                "topic": item.topic,
                "score": round(item.score, 4),
                "attempts": item.attempts,
                "correct": item.correct,
            }
            for item in masteries
        ]
        return {
            "student_id": student_id,
            "masteries": mastery_items,
            "weakest_topic": mastery_items[0]["topic"] if mastery_items else None,
            "recent_attempts": [
                {
                    "practice_id": attempt.practice_id,
                    "topic": topic,
                    "is_correct": attempt.is_correct,
                    "answer": attempt.answer,
                    "created_at": _iso(attempt.created_at),
                }
                for attempt, topic in recent_attempts
            ],
        }

    def start_practice(
        self,
        student_id: str,
        *,
        topic: str | None = None,
        difficulty: str | None = None,
    ) -> PracticeInfo:
        self.ensure_student(student_id)
        profile = self.get_profile(student_id)
        selected_topic = (topic or "").strip() or profile["weakest_topic"] or "列表"
        selected_difficulty = (difficulty or "basic").strip().lower()
        if selected_difficulty not in _DIFFICULTIES:
            raise LearningError("INVALID_DIFFICULTY", "难度只能是 basic、intermediate 或 advanced")

        evidence = self.knowledge.search(f"{selected_topic} 知识点 用法 示例", top_k=3)
        if not evidence:
            raise LearningError(
                "INSUFFICIENT_EVIDENCE",
                f"课程资料中没有找到「{selected_topic}」的足够内容，暂时不能出题",
            )
        try:
            draft = self.llm.generate_practice(
                topic=selected_topic,
                difficulty=selected_difficulty,
                evidence=[
                    f"《{item.document_title}》{item.heading}\n{item.content}" for item in evidence
                ],
                profile=profile,
            )
        except Exception as exc:
            raise LearningError("PRACTICE_GENERATION_FAILED", "题目生成失败，请稍后重试") from exc

        practice_id = str(uuid.uuid4())
        with self.database.session_factory() as session:
            session.add(
                PracticeSession(
                    id=practice_id,
                    student_id=student_id,
                    topic=selected_topic,
                    difficulty=selected_difficulty,
                    question=draft.question,
                    options=draft.options,
                    correct_index=draft.correct_index,
                    explanation=draft.explanation,
                    source_chunk_ids=[item.chunk_id for item in evidence],
                    status="pending",
                )
            )
            session.commit()
        return PracticeInfo(
            practice_id=practice_id,
            student_id=student_id,
            topic=selected_topic,
            difficulty=selected_difficulty,
            question=draft.question,
            options=draft.options,
            status="pending",
            sources=[item.to_tool_dict() for item in evidence],
        )

    def grade_practice(
        self,
        student_id: str,
        *,
        answer: str,
        practice_id: str | None = None,
    ) -> GradeResult:
        self.ensure_student(student_id)
        with self.database.session_factory() as session:
            practice = self._find_practice(session, student_id, practice_id)
            selected_index = self._normalize_answer(answer, practice.options)
            if selected_index is None:
                raise LearningError("INVALID_ANSWER", "请回答 A、B、C 或 D")
            if practice.status != "pending":
                raise LearningError("PRACTICE_ALREADY_ANSWERED", "这道练习已经提交过答案")

            is_correct = selected_index == practice.correct_index
            correct_answer = chr(65 + practice.correct_index)
            submitted_answer = chr(65 + selected_index)
            prefix = "回答正确。" if is_correct else f"正确答案是 {correct_answer}。"
            feedback = prefix + practice.explanation
            practice.status = "answered"
            practice.answered_at = utc_now()
            session.add(
                Attempt(
                    id=str(uuid.uuid4()),
                    practice_id=practice.id,
                    student_id=student_id,
                    answer=submitted_answer,
                    is_correct=is_correct,
                    feedback=feedback,
                )
            )
            mastery = session.scalar(
                select(Mastery).where(
                    Mastery.student_id == student_id,
                    Mastery.topic == practice.topic,
                )
            )
            if mastery is None:
                mastery = Mastery(
                    student_id=student_id,
                    topic=practice.topic,
                    score=0.0,
                    attempts=0,
                    correct=0,
                )
                session.add(mastery)
            mastery.attempts += 1
            mastery.correct += int(is_correct)
            mastery.score = mastery.correct / mastery.attempts
            session.commit()
            result = GradeResult(
                practice_id=practice.id,
                topic=practice.topic,
                submitted_answer=submitted_answer,
                correct_answer=correct_answer,
                is_correct=is_correct,
                feedback=feedback,
                score=mastery.score,
                attempts=mastery.attempts,
                correct=mastery.correct,
            )
        return result

    def practice_history(self, student_id: str, *, limit: int = 20) -> list[dict[str, Any]]:
        self.ensure_student(student_id)
        with self.database.session_factory() as session:
            rows = session.execute(
                select(PracticeSession, Attempt)
                .outerjoin(Attempt, Attempt.practice_id == PracticeSession.id)
                .where(PracticeSession.student_id == student_id)
                .order_by(PracticeSession.created_at.desc())
                .limit(min(max(limit, 1), 100))
            ).all()
        return [
            {
                "practice_id": practice.id,
                "topic": practice.topic,
                "difficulty": practice.difficulty,
                "question": practice.question,
                "options": practice.options,
                "status": practice.status,
                "submitted_answer": attempt.answer if attempt else None,
                "is_correct": attempt.is_correct if attempt else None,
                "feedback": attempt.feedback if attempt else None,
                "created_at": _iso(practice.created_at),
            }
            for practice, attempt in rows
        ]

    @staticmethod
    def _find_practice(
        session: Session, student_id: str, practice_id: str | None
    ) -> PracticeSession:
        if practice_id:
            practice = session.get(PracticeSession, practice_id)
            if practice is None or practice.student_id != student_id:
                raise LearningError("PRACTICE_NOT_FOUND", "没有找到这道练习")
            return practice
        practice = session.scalar(
            select(PracticeSession)
            .where(
                PracticeSession.student_id == student_id,
                PracticeSession.status == "pending",
            )
            .order_by(PracticeSession.created_at.desc())
            .limit(1)
        )
        if practice is None:
            raise LearningError("NO_PENDING_PRACTICE", "当前没有待作答的练习，请先让我出一道题")
        return practice

    @staticmethod
    def _normalize_answer(answer: str, options: list[str]) -> int | None:
        cleaned = answer.strip()
        if cleaned.upper() in {"A", "B", "C", "D"}:
            return ord(cleaned.upper()) - ord("A")
        if cleaned in {"0", "1", "2", "3"}:
            return int(cleaned)
        for index, option in enumerate(options):
            if cleaned == option.strip():
                return index
        return None


def _iso(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC).isoformat()
