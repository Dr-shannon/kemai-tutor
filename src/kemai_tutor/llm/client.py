"""模型客户端协议、离线演示实现和 OpenAI 兼容实现。"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from kemai_tutor.config import Settings
from kemai_tutor.llm.prompts import PRACTICE_PROMPT


@dataclass(slots=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(slots=True)
class AssistantTurn:
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)


class PracticeDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=4, max_length=500)
    options: list[str] = Field(min_length=4, max_length=4)
    correct_index: int = Field(ge=0, le=3)
    explanation: str = Field(min_length=4, max_length=500)

    @field_validator("options")
    @classmethod
    def options_must_be_distinct(cls, value: list[str]) -> list[str]:
        cleaned = [option.strip() for option in value]
        if any(not option for option in cleaned) or len(set(cleaned)) != 4:
            raise ValueError("四个选项必须非空且互不相同")
        return cleaned


class LLMClient(Protocol):
    name: str

    def next_turn(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> AssistantTurn: ...

    def generate_practice(
        self, *, topic: str, difficulty: str, evidence: list[str], profile: dict[str, Any]
    ) -> PracticeDraft: ...


class MockLLM:
    """遵循函数调用协议的可重复演示模型，不联网，用于展示完整工作流。"""

    name = "demo-rule-model"

    def next_turn(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> AssistantTurn:
        del tools
        last = messages[-1]
        if last.get("role") == "tool":
            return AssistantTurn(content=self._finish_from_tool(last))

        user_messages = [
            str(message.get("content", "")).strip()
            for message in messages
            if message.get("role") == "user"
        ]
        user_text = user_messages[-1] if user_messages else ""
        if (
            any(word in user_text for word in ("刚才", "上一个问题", "之前问", "还记得"))
            and len(user_messages) >= 2
        ):
            return AssistantTurn(content=f"你刚才问的是：{user_messages[-2]}")
        return self._choose_tool(user_text)

    def _choose_tool(self, text: str) -> AssistantTurn:
        lowered = text.lower()
        if any(
            word in text for word in ("学习进度", "学得怎么样", "薄弱点", "我的进度", "学习情况")
        ):
            return self._call("get_learning_profile", {})

        answer_patterns = (
            r"(?:答案是|答案选|我选|选择|提交答案|作答)\s*[:：]?\s*([A-Da-d]|[0-3])",
            r"^\s*([A-Da-d])\s*$",
        )
        for pattern in answer_patterns:
            match = re.search(pattern, text)
            if match:
                return self._call("grade_practice", {"answer": match.group(1)})

        if any(
            word in text
            for word in ("练习", "出题", "做题", "测验", "考考我", "实训", "想练", "练一下")
        ):
            arguments: dict[str, Any] = {}
            for keyword, topic in (
                ("元组", "元组"),
                ("列表", "列表"),
                ("循环", "循环"),
                ("函数", "函数"),
                ("字典", "字典"),
                ("条件", "条件判断"),
                ("变量", "变量与类型"),
            ):
                if keyword in text:
                    arguments["topic"] = topic
                    break
            if any(word in text for word in ("难", "挑战", "高级")):
                arguments["difficulty"] = "advanced"
            elif any(word in text for word in ("中等", "进阶")):
                arguments["difficulty"] = "intermediate"
            elif any(word in text for word in ("简单", "基础", "入门")):
                arguments["difficulty"] = "basic"
            return self._call("start_practice", arguments)

        query = text or lowered.strip()
        return self._call("search_course_materials", {"query": query, "top_k": 4})

    @staticmethod
    def _call(name: str, arguments: dict[str, Any]) -> AssistantTurn:
        return AssistantTurn(
            tool_calls=[ToolCall(id=f"demo-{name}", name=name, arguments=arguments)]
        )

    @staticmethod
    def _finish_from_tool(message: dict[str, Any]) -> str:
        name = str(message.get("name", ""))
        try:
            payload = json.loads(str(message.get("content", "{}")))
        except json.JSONDecodeError:
            return "工具返回了无法识别的内容，请稍后再试。"
        if not payload.get("ok", True):
            return f"这一步没有完成：{payload.get('error', '未知错误')}"

        if name == "search_course_materials":
            results = payload.get("results", [])
            if not results:
                return "现有课程资料不足以回答这个问题。请换一种问法，或向教师确认。"
            best = results[0]
            content = str(best["content"]).strip()
            title = str(best["document_title"])
            book_title = title if title.startswith("《") else f"《{title}》"
            return (
                f"根据{book_title}的「{best['heading']}」：\n\n{content}\n\n"
                "以上内容来自检索到的课程资料，你可以展开下方出处复核。"
            )

        if name == "get_learning_profile":
            masteries = payload.get("masteries", [])
            if not masteries:
                return "你还没有答题记录。可以先说“我想练循环”，完成一次练习后我就能追踪掌握情况。"
            lines = [
                f"· {item['topic']}：掌握度 {round(item['score'] * 100)}%，"
                f"答对 {item['correct']}/{item['attempts']} 次"
                for item in masteries
            ]
            weak = payload.get("weakest_topic")
            advice = f" 建议先复习「{weak}」。" if weak else ""
            return "这是你目前的学习记录：\n" + "\n".join(lines) + advice

        if name == "start_practice":
            options = "\n".join(
                f"{chr(65 + index)}. {option}" for index, option in enumerate(payload["options"])
            )
            return (
                f"练习编号：{payload['practice_id']}\n"
                f"知识点：{payload['topic']}｜难度：{payload['difficulty']}\n\n"
                f"{payload['question']}\n{options}\n\n"
                "请回复“答案是 A/B/C/D”（也可以直接回复字母）。"
            )

        if name == "grade_practice":
            return (
                f"{payload['feedback']}\n\n"
                f"「{payload['topic']}」当前掌握度：{round(payload['score'] * 100)}%。"
            )
        return str(payload.get("message", "操作已完成。"))

    def generate_practice(
        self, *, topic: str, difficulty: str, evidence: list[str], profile: dict[str, Any]
    ) -> PracticeDraft:
        del difficulty, evidence, profile
        bank: list[PracticeDraft] = [
            PracticeDraft(
                question="以下哪种写法可以修改列表第一个元素的值？",
                options=["numbers[0] = 10", "numbers(0) = 10", "numbers = 0", "numbers[1] = 10"],
                correct_index=0,
                explanation="列表使用从 0 开始的方括号索引，numbers[0] 表示第一个元素。",
            ),
            PracticeDraft(
                question="创建元组后，下面哪项操作通常是不允许的？",
                options=["读取第一个元素", "获取元组长度", "修改其中一个元素", "遍历元组"],
                correct_index=2,
                explanation="元组创建后不能修改已有元素，但可以读取、求长度和遍历。",
            ),
            PracticeDraft(
                question="for number in range(3): 循环体一共会执行几次？",
                options=["2 次", "3 次", "4 次", "无限次"],
                correct_index=1,
                explanation="range(3) 依次产生 0、1、2，共三个值，因此循环执行三次。",
            ),
            PracticeDraft(
                question="Python 函数中，哪条语句把计算结果交还给调用者？",
                options=["print", "input", "return", "break"],
                correct_index=2,
                explanation="return 结束函数并把一个值返回给调用位置；print 只负责显示。",
            ),
            PracticeDraft(
                question="字典中通常通过什么找到对应的值？",
                options=["键", "下标 0", "文件路径", "函数名"],
                correct_index=0,
                explanation="字典由键和值组成，通过键读取对应的值。",
            ),
        ]
        if any(word in topic for word in ("元组", "不可变")):
            return bank[1]
        if any(word in topic for word in ("循环", "for", "while")):
            return bank[2]
        if "函数" in topic:
            return bank[3]
        if "字典" in topic:
            return bank[4]
        return bank[0]


class OpenAIChatLLM:
    """使用 OpenAI 兼容 Chat Completions 接口执行真实工具调用。"""

    name = "openai-chat"

    def __init__(self, settings: Settings) -> None:
        if settings.llm_api_key is None:
            raise ValueError("llm_provider=openai 时必须设置 KEMAI_LLM_API_KEY")
        self.model = settings.llm_model
        self.disable_thinking = settings.llm_disable_thinking
        self.client = OpenAI(
            api_key=settings.llm_api_key.get_secret_value(),
            base_url=settings.llm_base_url or None,
            timeout=settings.llm_timeout_seconds,
        )

    def next_turn(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> AssistantTurn:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.1,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if self.disable_thinking:
            # DeepSeek Chat Completions 的非思考模式；工具循环无需回传隐藏推理内容。
            kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
        response = self.client.chat.completions.create(**kwargs)
        message = response.choices[0].message
        calls: list[ToolCall] = []
        for call in message.tool_calls or []:
            try:
                arguments = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                arguments = {}
            calls.append(ToolCall(call.id, call.function.name, arguments))
        return AssistantTurn(content=message.content, tool_calls=calls)

    def generate_practice(
        self, *, topic: str, difficulty: str, evidence: list[str], profile: dict[str, Any]
    ) -> PracticeDraft:
        prompt = PRACTICE_PROMPT.format(
            evidence="\n\n---\n\n".join(evidence),
            profile=json.dumps(profile, ensure_ascii=False),
            topic=topic,
            difficulty=difficulty,
        )
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "你只输出合法 JSON，不输出其他文字。"},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
        }
        if self.disable_thinking:
            kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
        response = self.client.chat.completions.create(**kwargs)
        raw = (response.choices[0].message.content or "").strip()
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE)
        try:
            return PracticeDraft.model_validate_json(raw)
        except ValidationError as exc:
            raise ValueError("模型没有返回符合要求的练习题 JSON") from exc


def build_llm(settings: Settings) -> LLMClient:
    if settings.llm_provider == "openai":
        return OpenAIChatLLM(settings)
    return MockLLM()


def tool_call_message(turn: AssistantTurn) -> dict[str, Any]:
    """转成 OpenAI 工具调用消息格式，同时便于持久化调试。"""

    return {
        "role": "assistant",
        "content": turn.content,
        "tool_calls": [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": json.dumps(call.arguments, ensure_ascii=False),
                },
            }
            for call in turn.tool_calls
        ],
    }
