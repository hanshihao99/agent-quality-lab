"""Write a concise GitHub Actions summary for a saved model evaluation."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def summary(path: Path) -> str:
    if not path.exists():
        return "## 定时模型评测\n\n未生成报告，请检查安装、模型下载和评测日志。\n"
    report = json.loads(path.read_text(encoding="utf-8"))
    lines = [
        "## 定时模型评测",
        "",
        f"模型：`{report['model']}` · 用例：{report['case_count']} · 工具执行：`{report['tool_execution_mode']}`",
        "",
        "| 指标 | 结果 |",
        "| --- | ---: |",
    ]
    for label, key in (
        ("任务成功率", "success_rate"),
        ("整组精确匹配率", "exact_match_rate"),
        ("问题精确率", "issue_precision"),
        ("问题召回率", "issue_recall"),
    ):
        lines.append(f"| {label} | {report[key]:.1%} |")
    lines += ["", "### 失败或不匹配的用例", ""]
    failures = [row for row in report["cases"] if not row["exact_match"]]
    if failures:
        lines += ["| 用例 | 状态 | 预期 | 实际 |", "| --- | --- | --- | --- |"]
        for row in failures:
            lines.append(
                f"| `{row['case']}` | {row['status']} | `{row['expected']}` | `{row['predicted']}` |"
            )
    else:
        lines.append("全部用例精确匹配。")
    lines += ["", "JSON 和 HTML 完整报告见本次运行的 Artifacts。", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    output = summary(args.report)
    print(output)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf-8") as stream:
            stream.write(output)


if __name__ == "__main__":
    main()
