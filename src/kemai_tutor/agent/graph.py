"""用 LangGraph 表达「模型决策 → 工具 → 再决策」的工作流。"""

from __future__ import annotations

import json
import time
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from kemai_tutor.agent.tools import TOOL_SPECS, ToolError, ToolExecutor
from kemai_tutor.llm.client import LLMClient, tool_call_message


class TutorState(TypedDict, total=False):
    student_id: str
    session_id: str
    messages: list[dict[str, Any]]
    citations: list[dict[str, Any]]
    tool_trace: list[dict[str, Any]]
    iterations: int


def build_tutor_graph(
    llm: LLMClient, tools: ToolExecutor, *, max_rounds: int = 6
) -> CompiledStateGraph:
    """每次模型回合后检查 tool_calls；有调用就进工具节点，否则结束。"""

    def call_model(state: TutorState) -> dict[str, Any]:
        turn = llm.next_turn(state["messages"], TOOL_SPECS)
        message = tool_call_message(turn)
        return {
            "messages": [*state["messages"], message],
        }

    def route_after_model(state: TutorState) -> Literal["tools", "finish"]:
        last_message = state["messages"][-1]
        if last_message.get("tool_calls") and state.get("iterations", 0) < max_rounds:
            return "tools"
        return "finish"

    def execute_tools(state: TutorState) -> dict[str, Any]:
        messages = list(state["messages"])
        citations = list(state.get("citations", []))
        trace = list(state.get("tool_trace", []))
        assistant_message = messages[-1]
        for call in assistant_message.get("tool_calls", []):
            name = call["function"]["name"]
            raw_arguments = call["function"].get("arguments", "{}")
            started = time.perf_counter()
            arguments: dict[str, Any] = {}
            try:
                arguments = json.loads(raw_arguments or "{}")
                if not isinstance(arguments, dict):
                    raise TypeError("工具参数必须是 JSON 对象")
                payload, new_sources = tools.execute(
                    name, arguments, student_id=state["student_id"]
                )
                ok = True
            except ToolError as exc:
                payload = {"ok": False, "error": exc.message, "code": exc.code}
                new_sources = []
                ok = False
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                arguments = {}
                payload = {
                    "ok": False,
                    "error": f"工具参数格式错误：{exc}",
                    "code": "INVALID_ARGUMENTS",
                }
                new_sources = []
                ok = False
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "name": name,
                    "content": json.dumps(payload, ensure_ascii=False),
                }
            )
            trace.append(
                {
                    "name": name,
                    "arguments": arguments,
                    "ok": ok,
                    "duration_ms": duration_ms,
                }
            )
            known_ids = {item["chunk_id"] for item in citations}
            citations.extend(item for item in new_sources if item["chunk_id"] not in known_ids)
        return {
            "messages": messages,
            "citations": citations,
            "tool_trace": trace,
            "iterations": state.get("iterations", 0) + 1,
        }

    builder = StateGraph(TutorState)
    builder.add_node("call_model", call_model)
    builder.add_node("tools", execute_tools)
    builder.add_edge(START, "call_model")
    builder.add_conditional_edges(
        "call_model",
        route_after_model,
        {"tools": "tools", "finish": END},
    )
    builder.add_edge("tools", "call_model")
    return builder.compile()
