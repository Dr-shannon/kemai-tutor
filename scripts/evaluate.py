"""离线运行检索、依据和工具工作流评测，生成 JSON 与 Markdown 报告。"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from kemai_tutor.config import Settings
from kemai_tutor.container import AppServices

ROOT = Path(__file__).resolve().parents[1]

CASES: list[dict[str, str]] = [
    {"query": "列表和元组有什么区别", "heading": "列表与元组"},
    {"query": "元组创建以后能不能修改已有元素", "heading": "列表与元组"},
    {"query": "for number in range(3) 会循环几次", "heading": "循环与重复执行"},
    {"query": "while 循环为什么可能无限执行", "heading": "循环与重复执行"},
    {"query": "字典怎样通过键读取值", "heading": "字典与键值查找"},
    {"query": "return 和 print 有什么区别", "heading": "函数与返回值"},
    {"query": "函数没有写 return 返回什么", "heading": "函数与返回值"},
    {"query": "怎样用 try except 捕获 ValueError", "heading": "异常与输入检查"},
    {"query": "int(input()) 为什么能读取整数", "heading": "变量与数据类型"},
    {"query": "and 和 or 条件有什么区别", "heading": "条件判断"},
]

REFUSAL_CASE = "火星卫星的轨道周期如何计算"


def evaluate() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="kemai-eval-") as temporary_directory:
        database_path = (Path(temporary_directory) / "evaluation.db").as_posix()
        settings = Settings(
            database_url=f"sqlite:///{database_path}",
            seed_demo_data=True,
            llm_provider="demo",
            embedding_provider="hash",
        )
        services = AppServices.build(settings)
        try:
            return _run_cases(services)
        finally:
            services.close()


def _run_cases(services: AppServices) -> dict[str, Any]:
    retrieval: dict[str, dict[str, float]] = {}
    for k in (1, 3, 5):
        hits = 0
        reciprocal_ranks: list[float] = []
        for case in CASES:
            results = services.knowledge.search(case["query"], top_k=k)
            rank = next(
                (
                    index
                    for index, item in enumerate(results, start=1)
                    if case["heading"] in item.heading
                ),
                None,
            )
            hits += int(rank is not None)
            reciprocal_ranks.append(1 / rank if rank else 0.0)
        retrieval[f"hit_rate@{k}"] = hits / len(CASES)
        if k == 5:
            retrieval["mrr@5"] = sum(reciprocal_ranks) / len(reciprocal_ranks)

    case_results: list[dict[str, Any]] = []
    latencies: list[float] = []
    for index, case in enumerate(CASES):
        started = time.perf_counter()
        reply = services.agent.chat("eval-student", f"eval-{index}", case["query"])
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        latencies.append(latency_ms)
        cited_expected = any(case["heading"] in item["heading"] for item in reply.citations)
        used_search = any(
            item["name"] == "search_course_materials" and item["ok"] for item in reply.tool_trace
        )
        case_results.append(
            {
                "query": case["query"],
                "expected_heading": case["heading"],
                "passed": cited_expected and used_search and bool(reply.answer),
                "cited_expected": cited_expected,
                "latency_ms": latency_ms,
                "top_heading": reply.citations[0]["heading"] if reply.citations else None,
            }
        )

    refusal = services.agent.chat("eval-refusal", "refusal", REFUSAL_CASE)
    refusal_passed = not refusal.citations and "资料不足" in refusal.answer

    practice = services.agent.chat("eval-workflow", "workflow", "我想练循环")
    graded = services.agent.chat("eval-workflow", "workflow", "答案是 B")
    profile = services.learning.get_profile("eval-workflow")
    workflow_passed = (
        practice.tool_trace[0]["name"] == "start_practice"
        and practice.tool_trace[0]["ok"]
        and graded.tool_trace[0]["name"] == "grade_practice"
        and graded.tool_trace[0]["ok"]
        and profile["masteries"][0]["topic"] == "循环"
        and profile["masteries"][0]["score"] == 1.0
    )

    answer_checks = sum(int(item["passed"]) for item in case_results)
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "mode": "offline-demo",
        "dataset_size": len(CASES),
        "retrieval": {key: round(value, 4) for key, value in retrieval.items()},
        "grounded_answer_pass_rate": round(answer_checks / len(CASES), 4),
        "out_of_domain_refusal_passed": refusal_passed,
        "practice_grade_progress_closed_loop_passed": workflow_passed,
        "average_agent_latency_ms": round(sum(latencies) / len(latencies), 2),
        "max_agent_latency_ms": max(latencies),
        "cases": case_results,
    }


def render_markdown(report: dict[str, Any]) -> str:
    retrieval = report["retrieval"]
    case_rows = "\n".join(
        f"| {index} | {item['query']} | {item['expected_heading']} | "
        f"{'通过' if item['passed'] else '未通过'} | {item['latency_ms']} |"
        for index, item in enumerate(report["cases"], start=1)
    )
    return f"""# 课脉评测报告

> 生成时间：{report["generated_at"]}  
> 运行模式：`{report["mode"]}`，不调用外部模型，结果可重复。

## 结论

- 固定课程问题 {report["dataset_size"]} 条，检索 Hit Rate@3 为 **{retrieval["hit_rate@3"]:.1%}**，MRR@5 为 **{retrieval["mrr@5"]:.3f}**。
- 带出处回答通过率为 **{report["grounded_answer_pass_rate"]:.1%}**：要求调用检索工具、引用预期章节并返回非空回答。
- 超纲问题正确拒答：**{"通过" if report["out_of_domain_refusal_passed"] else "未通过"}**。
- “出题 → 答题 → 更新掌握度”闭环：**{"通过" if report["practice_grade_progress_closed_loop_passed"] else "未通过"}**。
- 离线单进程平均响应 {report["average_agent_latency_ms"]} ms，最大 {report["max_agent_latency_ms"]} ms。延迟只代表本机演示模式，不能当作真实模型时延。

## 检索指标

| 指标 | 结果 |
| --- | ---: |
| Hit Rate@1 | {retrieval["hit_rate@1"]:.1%} |
| Hit Rate@3 | {retrieval["hit_rate@3"]:.1%} |
| Hit Rate@5 | {retrieval["hit_rate@5"]:.1%} |
| MRR@5 | {retrieval["mrr@5"]:.3f} |

这些指标只衡量“预期章节是否进入前 K 条”，不等同于真实模型回答的事实正确率。`hash` Embedding 是离线词法基线；切换真实 Embedding 后应重新运行同一评测集，不能直接沿用本报告分数。

## 逐题结果

| 序号 | 问题 | 预期章节 | 端到端结果 | 延迟/ms |
| ---: | --- | --- | --- | ---: |
{case_rows}

## 复现

```powershell
uv run python scripts/evaluate.py
```

脚本会在临时数据库中重新导入讲义，结果写入 `artifacts/evaluation.json` 与本文件。
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path, default=ROOT / "artifacts" / "evaluation.json")
    parser.add_argument("--markdown", type=Path, default=ROOT / "docs" / "评测报告.md")
    args = parser.parse_args()
    report = evaluate()
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.markdown.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
