"""Offline regression checks for task state, data quality, and final output."""

from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path

from agent_lab.quality_agent import QualityAgent, TOOLS


CASES = Path(__file__).parent / "cases.json"
QUALITY_CODES = {"missing_field", "duplicate_id", "version_mismatch"}


def issue_counts(issues: list[dict]) -> Counter:
    """Count full issue identities so duplicate findings and wrong details fail."""
    return Counter((x["code"], x["sample_id"], x["detail"]) for x in issues)


def evaluate() -> dict:
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    if not cases:
        raise ValueError("evaluation dataset is empty")
    results = []
    latencies = []
    true_positives = false_positives = false_negatives = completed = 0

    for case in cases:
        observed_statuses = []
        agent = QualityAgent()

        def observing_planner(observations: dict) -> str:
            observed_statuses.append(agent.query(task.task_id).status)
            return QualityAgent._plan(observations)

        agent.planner = observing_planner
        batch = case["batch"]
        task = agent.submit(batch)
        queued = agent.query(task.task_id).status == "queued"
        duplicate = agent.submit(batch)
        task = agent.process(task.task_id, fail_once_at=case.get("fail_once_at"))

        expected = issue_counts(case["expected_issues"])
        actual = issue_counts(task.issues)
        true_positives += sum((actual & expected).values())
        false_positives += sum((actual - expected).values())
        false_negatives += sum((expected - actual).values())
        completed += task.status == "succeeded"
        final_attempt_tools = [
            x["tool"] for x in task.trace if x.get("attempt") == task.attempts and "tool" in x
        ]
        retry_expected = bool(case.get("fail_once_at"))
        retry_events = [x for x in task.trace if x.get("event") == "retry_or_fail"]
        expected_quality = Counter({k: v for k, v in expected.items() if k[0] in QUALITY_CODES})
        actual_quality = Counter({k: v for k, v in actual.items() if k[0] in QUALITY_CODES})
        source_ids = {str(row.get("sample_id")) for row in batch["records"]}
        checks = {
            "task_state": queued and "running" in observed_statuses and task.status == "succeeded",
            "data_quality": actual_quality == expected_quality,
            "result_correctness": actual == expected,
            "tool_coverage": set(final_attempt_tools) == set(TOOLS) and len(final_attempt_tools) == len(TOOLS),
            "idempotency": task is duplicate and agent.process(task.task_id) is task,
            "retry": task.attempts == (2 if retry_expected else 1)
            and len(retry_events) == (1 if retry_expected else 0),
            "traceability": all(x.get("attempt") in range(1, task.attempts + 1) for x in task.trace)
            and all(x["sample_id"] in source_ids for x in task.issues),
        }
        latencies.append(task.elapsed_ms)
        results.append({"case": case["name"], "passed": checks, "actual_issues": task.issues})

    # Exercise the terminal failure state separately from successful dataset cases.
    failing_agent = QualityAgent(max_attempts=1, planner=lambda _: "invalid_tool")
    failed_task = failing_agent.submit(cases[0]["batch"])
    failed_task = failing_agent.process(failed_task.task_id)
    results.append({
        "case": "terminal_failure",
        "passed": {
            "task_state": failed_task.status == "failed" and failed_task.attempts == 1,
            "result_correctness": failed_task.issues == [] and bool(failed_task.error),
        },
        "actual_issues": failed_task.issues,
    })

    ordered = sorted(latencies)
    p95 = ordered[max(0, (95 * len(ordered) + 99) // 100 - 1)]
    categories = {name for row in results for name in row["passed"]}
    by_category = {
        name: sum(row["passed"][name] for row in results if name in row["passed"])
        / sum(name in row["passed"] for row in results)
        for name in sorted(categories)
    }
    checks = sum(len(row["passed"]) for row in results)
    passed_checks = sum(sum(row["passed"].values()) for row in results)
    return {
        "cases": len(results),
        "checks": checks,
        "passed_checks": passed_checks,
        "pass_rate": passed_checks / checks,
        "category_pass_rate": by_category,
        "issue_precision": true_positives / (true_positives + false_positives) if true_positives + false_positives else 1.0,
        "issue_recall": true_positives / (true_positives + false_negatives) if true_positives + false_negatives else 1.0,
        "task_completion_rate": completed / len(cases),
        "latency_ms": {"median": round(statistics.median(latencies), 3), "p95": round(p95, 3)},
        "results": results,
    }


def main() -> None:
    report = evaluate()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["pass_rate"] < 1.0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
