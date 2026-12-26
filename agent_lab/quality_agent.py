"""Plan-act-observe agent for checking a batch of labeled examples."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable


REQUIRED_FIELDS = ("sample_id", "text", "label", "source_version")
TOOLS = ("check_schema", "check_duplicates", "check_labels", "check_versions")


def issue(code: str, sample_id: str, detail: str) -> dict[str, str]:
    return {"code": code, "sample_id": sample_id, "detail": detail}


def check_schema(batch: dict[str, Any]) -> list[dict[str, str]]:
    problems = []
    for position, row in enumerate(batch["records"]):
        sid = str(row.get("sample_id", f"row:{position}"))
        for key in REQUIRED_FIELDS:
            if key not in row or row[key] is None or row[key] == "":
                problems.append(issue("missing_field", sid, key))
    return problems


def check_duplicates(batch: dict[str, Any]) -> list[dict[str, str]]:
    seen = set()
    problems = []
    for row in batch["records"]:
        sid = row.get("sample_id")
        if sid is None or sid == "":
            continue
        if sid in seen:
            problems.append(issue("duplicate_id", str(sid), "sample_id"))
        seen.add(sid)
    return problems


def check_labels(batch: dict[str, Any]) -> list[dict[str, str]]:
    """Toy labeling rule: 'good' -> positive, 'bad' -> negative."""
    problems = []
    for row in batch["records"]:
        text = str(row.get("text") or "").lower().split()
        label = row.get("label")
        sid = str(row.get("sample_id", "unknown"))
        if label is None or label == "":
            continue  # Schema tool reports missing values.
        expected = "positive" if "good" in text else "negative" if "bad" in text else None
        if label not in ("positive", "negative") or (expected and label != expected):
            problems.append(issue("label_mismatch", sid, f"expected={expected or 'positive|negative'}"))
    return problems


def check_versions(batch: dict[str, Any]) -> list[dict[str, str]]:
    expected = batch["version"]
    return [
        issue("version_mismatch", str(row.get("sample_id", "unknown")), f"expected={expected}")
        for row in batch["records"]
        if row.get("source_version") not in (None, "", expected)
    ]


TOOL_FUNCTIONS: dict[str, Callable[[dict[str, Any]], list[dict[str, str]]]] = {
    "check_schema": check_schema,
    "check_duplicates": check_duplicates,
    "check_labels": check_labels,
    "check_versions": check_versions,
}


@dataclass
class Task:
    task_id: str
    batch_id: str
    fingerprint: str
    status: str = "queued"
    attempts: int = 0
    issues: list[dict[str, str]] = field(default_factory=list)
    trace: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    elapsed_ms: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "batch_id": self.batch_id,
            "status": self.status,
            "attempts": self.attempts,
            "issues": self.issues,
            "trace": self.trace,
            "error": self.error,
            "elapsed_ms": self.elapsed_ms,
        }


class QualityAgent:
    """A deterministic agent whose planner chooses a tool from observations."""

    def __init__(self, max_attempts: int = 2, planner: Callable[[dict[str, Any]], str] | None = None):
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.max_attempts = max_attempts
        self.planner = planner or self._plan
        self.tasks: dict[str, Task] = {}
        self.batches: dict[str, dict[str, Any]] = {}

    def submit(self, batch: dict[str, Any]) -> Task:
        self._validate_batch(batch)
        payload = json.dumps(batch, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        fingerprint = hashlib.sha256(payload.encode()).hexdigest()
        task_id = hashlib.sha256(f"{batch['batch_id']}:{fingerprint}".encode()).hexdigest()[:16]
        if task_id in self.tasks:
            return self.tasks[task_id]  # Idempotent repeat submission.
        task = Task(task_id=task_id, batch_id=batch["batch_id"], fingerprint=fingerprint)
        self.tasks[task_id] = task
        self.batches[task_id] = json.loads(payload)  # Snapshot; caller cannot mutate queued work.
        return task

    def query(self, task_id: str) -> Task:
        return self.tasks[task_id]

    def process(self, task_id: str, fail_once_at: str | None = None) -> Task:
        task = self.query(task_id)
        if task.status in ("succeeded", "failed"):
            return task
        batch = self.batches[task_id]
        start = time.perf_counter()
        for attempt in range(1, self.max_attempts + 1):
            task.attempts = attempt
            task.status = "running"
            observations: dict[str, list[dict[str, str]]] = {}
            try:
                while True:
                    if len(observations) > len(TOOLS):
                        raise RuntimeError("tool call limit exceeded")
                    action = self.planner(observations)
                    if action not in (*TOOLS, "finish"):
                        raise ValueError(f"unknown tool: {action}")
                    if action in observations:
                        raise ValueError(f"repeated tool: {action}")
                    if action == "finish":
                        if set(observations) != set(TOOLS):
                            raise ValueError("planner finished before all quality checks")
                        task.issues = sorted(
                            (item for result in observations.values() for item in result),
                            key=lambda item: (item["code"], item["sample_id"], item["detail"]),
                        )
                        task.status = "succeeded"
                        task.error = None
                        break
                    if fail_once_at == action and attempt == 1:
                        raise RuntimeError(f"injected transient failure at {action}")
                    result = TOOL_FUNCTIONS[action](batch)
                    observations[action] = result
                    task.trace.append({"attempt": attempt, "tool": action, "issue_count": len(result)})
                break
            except Exception as exc:
                task.error = str(exc)
                task.trace.append({"attempt": attempt, "event": "retry_or_fail", "error": task.error})
                if attempt == self.max_attempts:
                    task.status = "failed"
        task.elapsed_ms += round((time.perf_counter() - start) * 1000, 3)
        return task

    @staticmethod
    def _plan(observations: dict[str, Any]) -> str:
        for tool in TOOLS:
            if tool not in observations:
                return tool
        return "finish"

    @staticmethod
    def _validate_batch(batch: dict[str, Any]) -> None:
        if not isinstance(batch, dict) or not isinstance(batch.get("batch_id"), str) or not batch["batch_id"]:
            raise ValueError("batch_id must be a nonempty string")
        if not isinstance(batch.get("version"), str) or not batch["version"]:
            raise ValueError("version must be a nonempty string")
        if not isinstance(batch.get("records"), list) or not all(isinstance(x, dict) for x in batch["records"]):
            raise ValueError("records must be a list of objects")
