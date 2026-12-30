from kemai_tutor.agent.graph import build_tutor_graph
from kemai_tutor.agent.tools import ToolExecutor
from kemai_tutor.container import AppServices
from kemai_tutor.llm.client import AssistantTurn, ToolCall


def test_grounded_answer_uses_retrieval_tool_and_citation(services: AppServices) -> None:
    reply = services.agent.chat("demo-student", "answer-session", "列表和元组有什么区别")

    assert reply.tool_trace[0]["name"] == "search_course_materials"
    assert reply.tool_trace[0]["ok"] is True
    assert "不可变" in reply.answer
    assert reply.citations
    assert "列表与元组" in reply.citations[0]["heading"]


def test_unknown_course_question_refuses_without_fabricating(services: AppServices) -> None:
    reply = services.agent.chat("demo-student", "refuse-session", "火星卫星的轨道周期如何计算")

    assert "资料不足" in reply.answer
    assert reply.citations == []


def test_practice_grade_and_progress_form_a_closed_loop(services: AppServices) -> None:
    started = services.agent.chat("demo-student", "practice-session", "我想练循环")
    assert started.tool_trace[0]["name"] == "start_practice"
    assert "练习编号" in started.answer
    assert started.citations[0]["heading"].endswith("循环与重复执行")

    graded = services.agent.chat("demo-student", "practice-session", "答案是 B")
    assert graded.tool_trace[0]["name"] == "grade_practice"
    assert graded.tool_trace[0]["ok"] is True
    assert "回答正确" in graded.answer

    profile = services.learning.get_profile("demo-student")
    assert profile["masteries"] == [{"topic": "循环", "score": 1.0, "attempts": 1, "correct": 1}]
    history = services.learning.practice_history("demo-student")
    assert history[0]["status"] == "answered"
    assert history[0]["is_correct"] is True


def test_conversation_history_supplies_memory(services: AppServices) -> None:
    first = "列表和元组有什么区别"
    services.agent.chat("memory-student", "memory-session", first)

    reply = services.agent.chat("memory-student", "memory-session", "我刚才问了什么")

    assert first in reply.answer
    assert reply.tool_trace == []
    with services.database.session_factory() as session:
        from sqlalchemy import func, select

        from kemai_tutor.storage.models import ChatMessage

        count = session.scalar(
            select(func.count(ChatMessage.id)).where(
                ChatMessage.student_id == "memory-student",
                ChatMessage.session_id == "memory-session",
            )
        )
    assert count == 4


class _LoopingLLM:
    name = "looping-test-model"

    def next_turn(self, messages, tools) -> AssistantTurn:
        del messages, tools
        return AssistantTurn(
            tool_calls=[ToolCall("loop-call", "search_course_materials", {"query": "列表"})]
        )

    def generate_practice(self, **kwargs):
        raise AssertionError("本测试不生成练习")


def test_tool_loop_has_a_strict_round_limit(services: AppServices) -> None:
    tools = ToolExecutor(services.knowledge, services.learning)
    graph = build_tutor_graph(_LoopingLLM(), tools, max_rounds=2)

    result = graph.invoke(
        {
            "student_id": "demo-student",
            "session_id": "limit",
            "messages": [{"role": "user", "content": "列表"}],
            "iterations": 0,
            "citations": [],
            "tool_trace": [],
        }
    )

    assert result["iterations"] == 2
    assert len(result["tool_trace"]) == 2
    assert result["messages"][-1]["role"] == "assistant"
