"""助教聊天服务：加载会话记忆、运行 LangGraph、保存回答与出处。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sqlalchemy import func, select

from kemai_tutor.agent.graph import build_tutor_graph
from kemai_tutor.agent.tools import ToolExecutor
from kemai_tutor.learning.service import LearningError, LearningService
from kemai_tutor.llm.client import LLMClient
from kemai_tutor.llm.prompts import TUTOR_SYSTEM_PROMPT
from kemai_tutor.storage.database import Database
from kemai_tutor.storage.models import ChatMessage


@dataclass(frozen=True, slots=True)
class ChatReply:
    student_id: str
    session_id: str
    answer: str
    citations: list[dict[str, Any]]
    tool_trace: list[dict[str, Any]]


class TutorAgent:
    def __init__(
        self,
        database: Database,
        learning: LearningService,
        llm: LLMClient,
        *,
        max_tool_rounds: int = 6,
        memory_window: int = 10,
    ) -> None:
        self.database = database
        self.learning = learning
        self.memory_window = memory_window
        tools = ToolExecutor(learning.knowledge, learning)
        self.graph = build_tutor_graph(llm, tools, max_rounds=max_tool_rounds)

    def chat(self, student_id: str, session_id: str, message: str) -> ChatReply:
        cleaned = message.strip()
        if not cleaned:
            raise LearningError("INVALID_MESSAGE", "消息不能为空")
        if len(cleaned) > 2000:
            raise LearningError("INVALID_MESSAGE", "单条消息不能超过 2000 个字符")
        if not session_id.strip() or len(session_id) > 80:
            raise LearningError("INVALID_SESSION_ID", "会话编号不能为空且不能超过 80 个字符")
        self.learning.ensure_student(student_id)

        with self.database.session_factory() as session:
            rows = list(
                session.scalars(
                    select(ChatMessage)
                    .where(
                        ChatMessage.student_id == student_id,
                        ChatMessage.session_id == session_id,
                    )
                    .order_by(ChatMessage.sequence.desc())
                    .limit(self.memory_window)
                )
            )
            rows.reverse()
            history = [{"role": row.role, "content": row.content} for row in rows]
            next_sequence = (
                int(
                    session.scalar(
                        select(func.max(ChatMessage.sequence)).where(
                            ChatMessage.student_id == student_id,
                            ChatMessage.session_id == session_id,
                        )
                    )
                    or -1
                )
                + 1
            )

        initial_messages: list[dict[str, Any]] = [
            {"role": "system", "content": TUTOR_SYSTEM_PROMPT},
            *history,
            {"role": "user", "content": cleaned},
        ]
        result = self.graph.invoke(
            {
                "student_id": student_id,
                "session_id": session_id,
                "messages": initial_messages,
                "citations": [],
                "tool_trace": [],
                "iterations": 0,
            },
            {"recursion_limit": 30},
        )
        answer = self._extract_answer(result["messages"])
        citations = result.get("citations", [])
        trace = result.get("tool_trace", [])

        with self.database.session_factory() as session:
            session.add_all(
                [
                    ChatMessage(
                        student_id=student_id,
                        session_id=session_id,
                        sequence=next_sequence,
                        role="user",
                        content=cleaned,
                        citations=[],
                        tool_trace=[],
                    ),
                    ChatMessage(
                        student_id=student_id,
                        session_id=session_id,
                        sequence=next_sequence + 1,
                        role="assistant",
                        content=answer,
                        citations=citations,
                        tool_trace=trace,
                    ),
                ]
            )
            session.commit()
        return ChatReply(student_id, session_id, answer, citations, trace)

    @staticmethod
    def _extract_answer(messages: list[dict[str, Any]]) -> str:
        for message in reversed(messages):
            if message.get("role") == "assistant" and message.get("content"):
                return str(message["content"]).strip()
        return "本轮工具调用达到上限，暂时无法完成回答。请缩小问题范围后重试。"
