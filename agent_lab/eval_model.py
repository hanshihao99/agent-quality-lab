"""Evaluate live model runs against a held-out, manually specified gold set."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from agent_lab.config import setting
from agent_lab.evidence import evidence_for_issue
from agent_lab.model_agent import ANSWER_FORMAT, FUNCTION_TOOLS, INSTRUCTIONS, ModelQualityAgent, integrity_findings


DATASET = Path(__file__).parent / "model_cases.json"
INTEGRITY_CODES = {"missing_field", "duplicate_id", "version_mismatch"}


def keys(issues: list[dict]) -> Counter:
    return Counter((item["code"], item["sample_id"]) for item in issues)


def percentile(values: list[float], percentage: int) -> float:
    ordered = sorted(values)
    return ordered[max(0, (percentage * len(ordered) + 99) // 100 - 1)]


def evaluate(model: str, client: Any = None, cases: list[dict] | None = None, agent: Any = None) -> dict:
    dataset_bytes = DATASET.read_bytes()
    cases = cases if cases is not None else json.loads(dataset_bytes)
    if not cases:
        raise ValueError("model evaluation dataset is empty")
    agent = agent or ModelQualityAgent(model=model, client=client)
    rows = []
    tp = fp = fn = 0
    for case in cases:
        run = agent.run(case["batch"])
        expected = keys(case["expected_issues"])
        predicted = keys(run.issues)
        tp += sum((expected & predicted).values())
        fp += sum((predicted - expected).values())
        fn += sum((expected - predicted).values())
        expected_integrity = Counter({key: count for key, count in expected.items() if key[0] in INTEGRITY_CODES})
        actual_integrity = keys(integrity_findings(case["batch"]))
        orchestrated = bool(run.trace) and all(entry.get("source") == "orchestrator" for entry in run.trace)
        valid_ids = {str(row.get("sample_id")) for row in case["batch"]["records"]}
        rows.append({
            "case": case["name"],
            "input_batch": case["batch"],
            "rule_findings": sorted([list(key) for key in actual_integrity.elements()]),
            "model_findings": sorted([list(key) for key in predicted.elements() if key[0] == "label_mismatch"]),
            "issue_evidence": [
                {"code": code, "sample_id": sample_id,
                 "source": "program_rule" if orchestrated and code in INTEGRITY_CODES else "model",
                 "evidence": evidence_for_issue(code, sample_id, case["batch"]),
                 **({"model_reason": run.model_reasons[sample_id]}
                    if code == "label_mismatch" and sample_id in run.model_reasons else {})}
                for code, sample_id in sorted(predicted.elements())
            ],
            "status": run.status,
            "error": run.error,
            "exact_match": predicted == expected and run.status == "succeeded",
            "verdict_correct": run.verdict == ("fail" if expected else "pass"),
            "tool_compliant": {entry["tool"] for entry in run.trace} == {"get_records", "check_integrity"}
            and len(run.trace) == 2,
            "tool_trace": run.trace,
            "tool_source": "orchestrator" if orchestrated else "model",
            "integrity_oracle_ok": actual_integrity == expected_integrity,
            "unsupported_findings": sum(count for (code, sid), count in predicted.items() if sid not in valid_ids),
            "expected": sorted([list(key) for key in expected.elements()]),
            "predicted": sorted([list(key) for key in predicted.elements()]),
            "latency_ms": run.latency_ms,
            "retries": run.retries,
            "attempt_errors": run.attempt_errors,
            "input_tokens": run.input_tokens,
            "output_tokens": run.output_tokens,
        })
    latencies = [row["latency_ms"] for row in rows]
    return {
        "model": model,
        "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
        "prompt_sha256": hashlib.sha256(getattr(agent, "prompt", INSTRUCTIONS).encode()).hexdigest(),
        "tool_execution_mode": "orchestrator" if all(
            row["tool_source"] == "orchestrator" for row in rows
        ) else "model",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "case_count": len(rows),
        "success_rate": sum(row["status"] == "succeeded" for row in rows) / len(rows),
        "first_pass_success_rate": sum(row["status"] == "succeeded" and row["retries"] == 0 for row in rows) / len(rows),
        "retry_count": sum(row["retries"] for row in rows),
        "exact_match_rate": sum(row["exact_match"] for row in rows) / len(rows),
        "verdict_accuracy": sum(row["verdict_correct"] for row in rows) / len(rows),
        "tool_compliance_rate": sum(row["tool_compliant"] for row in rows) / len(rows),
        "integrity_oracle_rate": sum(row["integrity_oracle_ok"] for row in rows) / len(rows),
        "issue_precision": tp / (tp + fp) if tp + fp else 1.0,
        "issue_recall": tp / (tp + fn) if tp + fn else 1.0,
        "unsupported_findings": sum(row["unsupported_findings"] for row in rows),
        "latency_ms": {"median": round(statistics.median(latencies), 3), "p95": round(percentile(latencies, 95), 3)},
        "tokens": {"input": sum(row["input_tokens"] for row in rows), "output": sum(row["output_tokens"] for row in rows)},
        "cases": rows,
    }


class MockResponses:
    """Harness smoke test only; it does not measure model quality."""

    def __init__(self, gold: dict[str, list[dict]]):
        self.gold = gold

    def create(self, **kwargs: Any) -> Any:
        history = kwargs["input"]
        batch_id = history[0]["content"].split("Investigate batch ", 1)[1].rstrip(".")
        if not any(isinstance(x, dict) and x.get("type") == "function_call_output" for x in history):
            calls = [
                SimpleNamespace(type="function_call", name=name, arguments="{}", call_id=f"call_{name}")
                for name in ("get_records", "check_integrity")
            ]
            return SimpleNamespace(status="completed", output=calls, output_text="", usage=None)
        issues = [dict(item, detail="fixture answer") for item in self.gold[batch_id]]
        answer = {"verdict": "fail" if issues else "pass", "summary": "mock fixture", "issues": issues}
        return SimpleNamespace(status="completed", output=[], output_text=json.dumps(answer), usage=None)


def deepseek_agent(model: str, api_key: str, base_url: str = "https://api.deepseek.com") -> Any:
    """Use a Responses-compatible endpoint with DeepSeek's tool and format fields."""
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=base_url, timeout=180, max_retries=1)
    local_endpoint = base_url.startswith(("http://127.0.0.1:", "http://localhost:"))
    if local_endpoint:
        from agent_lab.local_agent import OllamaQualityAgent

        def transport(payload: dict) -> dict:
            token_limit = payload["options"]["num_predict"]
            response = client.responses.create(
                model=model,
                instructions=payload["messages"][0]["content"],
                input=[payload["messages"][1]],
                text={"format": {"type": "json_schema", "name": "local_quality", "schema": payload["format"]}},
                max_output_tokens=token_limit,
                extra_body={"think": False},
                store=False,
            )
            usage = response.usage
            output_tokens = getattr(usage, "output_tokens", 0) or 0
            return {
                "message": {"content": response.output_text},
                "prompt_eval_count": getattr(usage, "input_tokens", 0) or 0,
                "eval_count": output_tokens,
                "done_reason": "length" if response.status == "incomplete" or
                (not response.output_text and output_tokens >= token_limit) else "stop",
            }

        return OllamaQualityAgent(model=model, transport=transport)
    tools = [{key: value for key, value in tool.items() if key != "strict"} for tool in FUNCTION_TOOLS]
    answer_format = {"format": {key: value for key, value in ANSWER_FORMAT["format"].items() if key != "strict"}}
    return ModelQualityAgent(model=model, client=client, tools=tools, answer_format=answer_format)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate data-quality Agent model effects")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live", action="store_true", help="Call OpenAI API using OPENAI_API_KEY")
    mode.add_argument("--mock", action="store_true", help="Test the evaluation harness without API calls")
    mode.add_argument("--local", action="store_true", help="Call a local Ollama model without an API key")
    mode.add_argument("--deepseek", action="store_true", help="Call DeepSeek API using DEEPSEEK_API_KEY")
    parser.add_argument("--model", default=None)
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--output", type=Path, help="Save JSON report at this path")
    parser.add_argument("--min-exact", type=float, default=0.8)
    args = parser.parse_args()
    if args.model is None:
        if args.local:
            args.model = "deepseek-r1:8b"
        elif args.deepseek:
            args.model = setting("DEEPSEEK_MODEL") or "deepseek-flash"
        else:
            args.model = setting("OPENAI_MODEL") or "gpt-6-luna"
    cases = json.loads(DATASET.read_text(encoding="utf-8"))
    client = None
    agent = None
    if args.mock:
        gold = {case["batch"]["batch_id"]: case["expected_issues"] for case in cases}
        client = SimpleNamespace(responses=MockResponses(gold))
    if args.live and (not setting("OPENAI_API_KEY") or setting("OPENAI_API_KEY") == "replace_with_your_key"):
        parser.error("configure OPENAI_API_KEY in .env or the environment for --live")
    if args.deepseek:
        api_key = setting("DEEPSEEK_API_KEY")
        if not api_key or api_key == "replace_with_your_key":
            parser.error("configure DEEPSEEK_API_KEY in .env or the environment for --deepseek")
        agent = deepseek_agent(args.model, api_key, setting("DEEPSEEK_BASE_URL") or "https://api.deepseek.com")
    if args.local:
        from agent_lab.local_agent import OllamaQualityAgent

        agent = OllamaQualityAgent(model=args.model, base_url=args.ollama_url)
        try:
            from urllib.request import urlopen

            with urlopen(f"{args.ollama_url.rstrip('/')}/api/tags", timeout=3) as response:
                installed = {item["name"] for item in json.load(response).get("models", [])}
        except Exception as exc:
            parser.error(f"cannot reach Ollama at {args.ollama_url}: {exc}")
        if args.model not in installed:
            parser.error(f"model {args.model} is not installed; run: ollama pull {args.model}")
    report = evaluate(args.model, client=client, cases=cases, agent=agent)
    report["mode"] = "local" if args.local else "deepseek" if args.deepseek else "mock" if args.mock else "live"
    output = args.output or Path("reports") / f"{report['mode']}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "mode", "model", "tool_execution_mode", "case_count", "success_rate", "first_pass_success_rate", "retry_count", "exact_match_rate", "issue_precision",
        "issue_recall", "tool_compliance_rate", "unsupported_findings", "latency_ms", "tokens"
    )}, ensure_ascii=False, indent=2))
    print(f"Report: {output}")
    if report["success_rate"] < 1 or report["tool_compliance_rate"] < 1 or report["exact_match_rate"] < args.min_exact:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
