"""助教可调用的受控工具。学生编号由服务端注入，不由模型自由指定。"""

from __future__ import annotations

from typing import Any

from kemai_tutor.learning.service import LearningError, LearningService
from kemai_tutor.retrieval.service import KnowledgeError, KnowledgeService

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_course_materials",
            "description": "检索教师上传的课程资料。回答任何课程概念问题前先调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "要在课程资料中查找的问题"},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 8},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_learning_profile",
            "description": "读取当前学生的知识点掌握度、最薄弱知识点和最近答题记录。",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "start_practice",
            "description": "根据课程资料和学生画像生成一道单项选择题并保存为待作答练习。",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string", "description": "可选知识点；不传则由学习画像选择"},
                    "difficulty": {
                        "type": "string",
                        "enum": ["basic", "intermediate", "advanced"],
                    },
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grade_practice",
            "description": "提交当前学生最近待作答练习的答案，返回评分并更新掌握度。",
            "parameters": {
                "type": "object",
                "properties": {
                    "answer": {"type": "string", "description": "A、B、C、D 中的一项"},
                    "practice_id": {"type": "string", "description": "可选的练习编号"},
                },
                "required": ["answer"],
                "additionalProperties": False,
            },
        },
    },
]


class ToolError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class ToolExecutor:
    def __init__(self, knowledge: KnowledgeService, learning: LearningService) -> None:
        self.knowledge = knowledge
        self.learning = learning

    def execute(
        self, name: str, arguments: dict[str, Any], *, student_id: str
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        try:
            if name == "search_course_materials":
                return self._search(arguments)
            if name == "get_learning_profile":
                return {"ok": True, **self.learning.get_profile(student_id)}, []
            if name == "start_practice":
                return self._start_practice(student_id, arguments)
            if name == "grade_practice":
                return self._grade(student_id, arguments)
        except (KnowledgeError, LearningError) as exc:
            raise ToolError(exc.code, exc.message) from exc
        raise ToolError("UNKNOWN_TOOL", f"不存在名为 {name} 的工具")

    def _search(self, arguments: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        query = arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ToolError("INVALID_ARGUMENTS", "检索词不能为空")
        top_k = arguments.get("top_k", 4)
        if not isinstance(top_k, int) or isinstance(top_k, bool):
            raise ToolError("INVALID_ARGUMENTS", "top_k 必须是整数")
        results = self.knowledge.search(query, top_k=top_k)
        payloads = [item.to_tool_dict() for item in results]
        return {"ok": True, "query": query, "results": payloads}, payloads

    def _start_practice(
        self, student_id: str, arguments: dict[str, Any]
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        topic = arguments.get("topic")
        difficulty = arguments.get("difficulty")
        if topic is not None and not isinstance(topic, str):
            raise ToolError("INVALID_ARGUMENTS", "topic 必须是字符串")
        if difficulty is not None and not isinstance(difficulty, str):
            raise ToolError("INVALID_ARGUMENTS", "difficulty 必须是字符串")
        practice = self.learning.start_practice(student_id, topic=topic, difficulty=difficulty)
        payload = practice.to_tool_dict()
        sources = payload.pop("sources")
        return {"ok": True, **payload}, sources

    def _grade(
        self, student_id: str, arguments: dict[str, Any]
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        answer = arguments.get("answer")
        practice_id = arguments.get("practice_id")
        if not isinstance(answer, str) or not answer.strip():
            raise ToolError("INVALID_ARGUMENTS", "answer 不能为空")
        if practice_id is not None and not isinstance(practice_id, str):
            raise ToolError("INVALID_ARGUMENTS", "practice_id 必须是字符串")
        result = self.learning.grade_practice(student_id, answer=answer, practice_id=practice_id)
        return {"ok": True, **result.to_tool_dict()}, []
