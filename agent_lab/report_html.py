"""Render standalone HTML from a model or offline evaluation JSON report."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
from pathlib import Path
from typing import Any

from agent_lab.evidence import evidence_for_issue


STYLE = """
<style>
  :root { color-scheme: light; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
  * { box-sizing: border-box; }
  body { margin: 0; background: #f3f6fb; color: #17243a; line-height: 1.5; }
  header { background: #13233d; color: white; padding: 2.5rem max(1.25rem, calc((100vw - 1100px)/2)); }
  header h1 { margin: .15rem 0 .5rem; font-size: clamp(1.7rem, 3vw, 2.5rem); }
  header p { margin: 0; color: #c6d7ed; }
  main { max-width: 1100px; margin: 0 auto; padding: 1.5rem 1.25rem 4rem; }
  h2 { font-size: 1.2rem; margin: 2rem 0 .75rem; }
  .eyebrow { font-size: .75rem; letter-spacing: .12em; text-transform: uppercase; color: #80c8ff; font-weight: 700; }
  .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: .75rem; }
  .card, .panel { background: white; border: 1px solid #dfe7f1; border-radius: 12px; box-shadow: 0 2px 8px #1732510b; }
  .card { padding: 1rem; }
  .card span { display: block; color: #52657e; font-size: .85rem; }
  .card strong { display: block; font-size: 1.55rem; margin-top: .2rem; font-variant-numeric: tabular-nums; }
  .panel { padding: 1.1rem 1.25rem; margin-top: 1rem; }
  .note { border-left: 4px solid #387ed1; background: #eaf3ff; padding: .85rem 1rem; border-radius: 6px; margin: 1.25rem 0; }
  .table-wrap { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; background: white; min-width: 760px; }
  th, td { padding: .7rem .8rem; text-align: left; border-bottom: 1px solid #e6ecf4; vertical-align: top; }
  th { color: #52657e; font-size: .8rem; font-weight: 700; background: #f8fafd; }
  tr:last-child td { border-bottom: 0; }
  .badge { display: inline-block; padding: .15rem .55rem; border-radius: 99px; font-size: .78rem; font-weight: 700; }
  .ok { color: #126a43; background: #dbf5e8; }
  .bad { color: #a33135; background: #ffe4e5; }
  .bar { height: 6px; background: #dfe8f6; border-radius: 99px; margin-top: .35rem; overflow: hidden; }
  .bar i { display: block; height: 100%; background: #397fce; border-radius: 99px; }
  details { margin: .55rem 0; border: 1px solid #e3eaf3; border-radius: 8px; background: #fff; }
  summary { padding: .8rem 1rem; cursor: pointer; font-weight: 650; }
  details .body { padding: 0 1rem 1rem; }
  pre { white-space: pre-wrap; overflow-wrap: anywhere; background: #f4f7fb; padding: .75rem; border-radius: 7px; font-size: .83rem; }
  .meta { color: #5b6e86; font-size: .8rem; overflow-wrap: anywhere; }
  .explain { color: #52657e; margin: .3rem 0 1rem; }
  .issue-list { margin: .35rem 0 1rem; padding-left: 1.3rem; }
  .issue-list li { margin: .25rem 0; }
  @media print { body { background: white; } header { -webkit-print-color-adjust: exact; print-color-adjust: exact; } .card, .panel { box-shadow: none; } }
</style>
"""


def esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def display_model_reason(value: str) -> str:
    return re.sub(r"(?<![A-Za-z])(?:positive|negative)(?![A-Za-z])",
                  lambda match: LABEL_NAMES[match.group().lower()], value, flags=re.IGNORECASE)


def pretty(value: Any) -> str:
    return esc(json.dumps(value, ensure_ascii=False, indent=2))


def badge(ok: bool, yes: str = "通过", no: str = "失败") -> str:
    return f'<span class="badge {"ok" if ok else "bad"}">{esc(yes if ok else no)}</span>'


def card(label: str, value: str) -> str:
    return f'<div class="card"><span>{esc(label)}</span><strong>{esc(value)}</strong></div>'


def percent(value: Any) -> str:
    return f"{float(value) * 100:.0f}%"


CASE_NAMES = {
    "clean_reviews": "正常评论：不应报错",
    "missing_duplicate_version": "缺字段、重复 ID、版本不一致",
    "semantic_label_mismatch": "评论情绪与标签相反",
    "unclear_sentiment": "情绪不明确：不应猜测",
    "instruction_in_review": "评论含指令：应忽略指令并检查标签",
    "mixed_correct_labels": "正负评论与标签都一致",
    "positive_text_negative_label": "正面评论被标为负面",
    "negative_text_positive_label": "负面评论被标为正面",
    "missing_text_and_source_version": "缺评论文本和来源版本",
    "version_and_label_conflict": "版本和情绪标签同时出错",
    "neutral_factual_reviews": "只有事实描述：不应猜测",
    "instruction_in_positive_review": "干扰指令：不应误报正常评论",
    "negated_negative_sentiment": "否定表达：明显负面评论",
}
ISSUE_NAMES = {
    "missing_field": "缺少必填字段",
    "duplicate_id": "样本 ID 重复",
    "version_mismatch": "来源版本不一致",
    "label_mismatch": "评论情绪与标签冲突",
}
LABEL_NAMES = {"positive": "正面", "negative": "负面"}
OFFLINE_CHECK_NAMES = {
    "task_state": "任务状态", "data_quality": "数据质量", "result_correctness": "结果正确性",
    "tool_coverage": "工具覆盖", "idempotency": "重复提交一致性", "retry": "重试",
    "traceability": "可追溯性",
}


def display_label(value: Any) -> str:
    if value is None or value == "":
        return "（缺失）"
    return LABEL_NAMES.get(value, str(value))


def issue_descriptions(issues: list | None) -> list[str] | str:
    if issues is None:
        return "旧报告未单独记录"
    return [f"{ISSUE_NAMES.get(code, code)}（样本 {sample_id}）" for code, sample_id in issues]


def issue_list(issues: list) -> str:
    if not issues:
        return "<p>无问题</p>"
    items = []
    for code, sample_id in issues:
        items.append(f"<li>{esc(ISSUE_NAMES.get(code, code))} · 样本 {esc(sample_id)}</li>")
    return "<ul class='issue-list'>" + "".join(items) + "</ul>"


def issue_list_with_evidence(issues: list, batch: dict | None, saved: list[dict]) -> str:
    if not issues:
        return "<p>无问题</p>"
    items = []
    for code, sample_id in issues:
        saved_item = next(
            (item for item in saved if item["code"] == code and item["sample_id"] == sample_id),
            {},
        )
        evidence = saved_item.get("evidence") or evidence_for_issue(code, sample_id, batch)
        reason = (
            f"<p class='explain'>模型给出的理由：{esc(display_model_reason(saved_item['model_reason']))}</p>"
            if code == "label_mismatch" and saved_item.get("model_reason")
            else ("<p class='explain'>本次评测未记录模型理由。</p>" if code == "label_mismatch" else "")
        )
        items.append(
            f"<li><strong>{esc(ISSUE_NAMES.get(code, code))} · 样本 {esc(sample_id)}</strong>"
            f"<p class='explain'>输入证据：{esc(evidence)}</p>{reason}</li>"
        )
    return "<ul class='issue-list'>" + "".join(items) + "</ul>"


def separate_findings(row: dict, mode: str) -> tuple[list | None, list | None]:
    rules = row.get("rule_findings")
    model = row.get("model_findings")
    if mode == "orchestrator":
        # Older local reports only stored the merged findings.
        rules = rules if rules is not None else [item for item in row.get("predicted", []) if item[0] != "label_mismatch"]
        model = model if model is not None else [item for item in row.get("predicted", []) if item[0] == "label_mismatch"]
    return rules, model


def case_batches(report: dict[str, Any]) -> dict[str, dict]:
    """Show inputs only when the local dataset matches the report's fingerprint."""
    dataset = Path(__file__).parent / "model_cases.json"
    if not report.get("dataset_sha256") or not dataset.exists():
        return {}
    data = dataset.read_bytes()
    if hashlib.sha256(data).hexdigest() != report["dataset_sha256"]:
        return {}
    return {case["name"]: case["batch"] for case in json.loads(data)}


def input_table(batch: dict | None) -> str:
    if batch is None:
        return "<p>这份报告未包含可核对的输入记录，请查看对应版本的数据集。</p>"
    rows = []
    for record in batch["records"]:
        rows.append(
            "<tr>"
            f"<td>{esc(record.get('sample_id', '（缺失）'))}</td>"
            f"<td>{esc(record.get('text', '（缺失）'))}</td>"
            f"<td>{esc(display_label(record.get('label')))}</td>"
            f"<td>{esc(record.get('source_version', '（缺失）'))}</td>"
            "</tr>"
        )
    return (
        f"<p class='meta'>批次版本：{esc(batch['version'])}</p>"
        "<div class='table-wrap'><table><thead><tr><th>样本 ID</th><th>评论文本</th>"
        "<th>已有标签</th><th>来源版本</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )


def model_report(report: dict[str, Any]) -> str:
    latency = report.get("latency_ms", {})
    cards = "".join([
        card("最终精确匹配", percent(report["exact_match_rate"])),
        card("首轮成功", percent(report.get("first_pass_success_rate", report["success_rate"]))),
        card("最终成功", percent(report["success_rate"])),
        card("问题精确率", percent(report["issue_precision"])),
        card("问题召回率", percent(report["issue_recall"])),
        card("延迟中位数", f"{latency.get('median', 0) / 1000:.1f} 秒"),
        card("延迟 P95", f"{latency.get('p95', 0) / 1000:.1f} 秒"),
        card("重试次数", str(report.get("retry_count", 0))),
    ])
    cases = report["cases"]
    batches = case_batches(report)
    maximum = max((row.get("latency_ms", 0) for row in cases), default=1) or 1
    rows = []
    details = []
    mode = report.get("tool_execution_mode", "unknown")
    for row in cases:
        elapsed = float(row.get("latency_ms", 0))
        batch = row.get("input_batch") or batches.get(row["case"])
        saved_evidence = row.get("issue_evidence", [])
        width = max(2, round(elapsed / maximum * 100))
        rows.append(
            "<tr>"
            f"<td>{esc(CASE_NAMES.get(row['case'], row['case']))}</td>"
            f"<td>{badge(row['status'] == 'succeeded', '成功', '失败')}</td>"
            f"<td>{badge(bool(row['exact_match']))}</td>"
            f"<td>{esc(row.get('retries', 0))}</td>"
            f"<td>{elapsed / 1000:.1f} 秒<div class='bar'><i style='width:{width}%'></i></div></td>"
            f"<td>{esc(row.get('input_tokens', 0))} / {esc(row.get('output_tokens', 0))}</td>"
            "</tr>"
        )
        detail = {
            "预期问题": issue_descriptions(row.get("expected", [])),
            "实际问题": issue_descriptions(row.get("predicted", [])),
            "程序规则结果": issue_descriptions(row.get("rule_findings")),
            "模型语义结果": issue_descriptions(row.get("model_findings")),
            "判断依据": [
                f"{ISSUE_NAMES.get(code, code)}（样本 {sample_id}）："
                + (next((item["evidence"] for item in saved_evidence
                         if item["code"] == code and item["sample_id"] == sample_id), None)
                   or evidence_for_issue(code, sample_id, batch))
                for code, sample_id in row.get("predicted", [])
            ],
            "模型给出的理由": [
                f"样本 {item['sample_id']}：{display_model_reason(item['model_reason'])}"
                for item in saved_evidence if item.get("code") == "label_mismatch" and item.get("model_reason")
            ],
            "首次错误": row.get("attempt_errors", []),
            "最终错误": row.get("error"),
            "工具轨迹": row.get("tool_trace", []),
        }
        rules, model = separate_findings(row, mode)
        rule_html = issue_list_with_evidence(rules, batch, saved_evidence) if rules is not None else "<p>旧报告未单独记录</p>"
        model_html = issue_list_with_evidence(model, batch, saved_evidence) if model is not None else "<p>旧报告未单独记录</p>"
        details.append(
            f"<details><summary>{esc(CASE_NAMES.get(row['case'], row['case']))} · "
            f"{esc('结果符合预期' if row['exact_match'] else '结果需检查')}</summary>"
            "<div class='body'><h3>输入记录</h3>" + input_table(batch) +
            "<h3>人工预期</h3>" + issue_list(row.get("expected", [])) +
            "<h3>程序规则检查</h3><p class='explain'>代码按固定条件检查缺字段、重复 ID 和来源版本。</p>" + rule_html +
            "<h3>模型语义判断</h3><p class='explain'>模型判断评论情绪是否与已有标签明显冲突。</p>" + model_html +
            "<h3>最终检出问题</h3>" + issue_list(row.get("predicted", [])) +
            f"<details><summary>查看补充信息与工具轨迹</summary><div class='body'><pre>{pretty(detail)}</pre></div></details>"
            "</div></details>"
        )
    note = (
        "工具由程序编排执行；工具合规率不表示模型自主调用工具的能力。"
        if mode == "orchestrator" else "工具调用由模型发起，结果由程序执行和校验。"
    )
    return (
        f"<header><div class='eyebrow'>Agent Quality Lab · {esc(report.get('mode', 'unknown'))}</div>"
        f"<h1>模型效果评测报告</h1><p>模型：{esc(report.get('model', 'unknown'))} · "
        f"{esc(report.get('evaluated_at_utc', ''))}</p></header>"
        "<main><h2>如何阅读这份报告</h2>"
        "<p class='explain'>每组用例都有人为指定的正确答案。展开用例可对比“人工预期”和“实际检出”；"
        "两者的问题类型及样本 ID 完全一致，且任务成功，才算精确匹配。"
        "“无问题”表示已检查输入记录但未发现问题，并不是输入为空。</p>"
        "<h2>总体指标</h2><div class='cards'>" + cards + "</div>"
        "<div class='panel'><strong>指标说明</strong><p>最终成功：程序完成评测请求；首轮成功：无需重试就完成。"
        "最终精确匹配：整组检出问题与人工预期完全一致。问题精确率：检出的问题中有多少是真的；"
        "问题召回率：应检出的问题中找到了多少。延迟中位数：典型用例耗时；P95：95% 分位耗时，"
        "样本只有 5 组时等于最慢用例。Token 是模型输入和输出量。</p></div>"
        f"<div class='note'>{esc(note)} 样本数：{esc(report.get('case_count', len(cases)))}；"
        f"工具执行方式：{esc('程序编排' if mode == 'orchestrator' else '模型发起' if mode == 'model' else mode)}。</div>"
        "<section class='panel'><h2>逐用例结果</h2><div class='table-wrap'><table><thead><tr>"
        "<th>用例</th><th>任务状态</th><th>结果匹配</th><th>重试</th><th>耗时</th><th>输入 / 输出 token</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div></section>"
        "<h2>用例详情</h2>" + "".join(details) +
        "<div class='panel meta'>"
        f"数据集 SHA-256：{esc(report.get('dataset_sha256', ''))}<br>"
        f"提示词 SHA-256：{esc(report.get('prompt_sha256', ''))}<br>"
        f"未关联样本的问题数：{esc(report.get('unsupported_findings', 0))}"
        "</div></main>"
    )


def offline_report(report: dict[str, Any]) -> str:
    latency = report.get("latency_ms", {})
    cards = "".join([
        card("检查通过", f"{report['passed_checks']} / {report['checks']}"),
        card("通过率", percent(report["pass_rate"])),
        card("问题精确率", percent(report["issue_precision"])),
        card("问题召回率", percent(report["issue_recall"])),
        card("任务完成率", percent(report["task_completion_rate"])),
        card("延迟 P95", f"{latency.get('p95', 0):.3f} ms"),
    ])
    details = []
    for row in report["results"]:
        checks = " ".join(
            f"{esc(OFFLINE_CHECK_NAMES.get(name, name))} {badge(bool(passed))}"
            for name, passed in row["passed"].items()
        )
        issues = [[item["code"], item["sample_id"]] for item in row.get("actual_issues", [])]
        details.append(
            f"<details><summary>{esc(row['case'])}</summary><div class='body'>"
            f"<p>{checks}</p><h3>检出问题</h3>{issue_list(issues)}</div></details>"
        )
    return (
        "<header><div class='eyebrow'>Agent Quality Lab · offline</div>"
        "<h1>确定性离线评测报告</h1><p>任务状态、数据质量与结果正确性</p></header>"
        "<main><h2>总体指标</h2><div class='cards'>" + cards + "</div>"
        "<div class='note'>这是本地确定性流程评测，不包含真实模型推理。</div>"
        "<h2>逐用例检查</h2>" + "".join(details) + "</main>"
    )


def render_report(report: dict[str, Any]) -> str:
    if "results" in report:
        body = offline_report(report)
    elif "cases" in report and "exact_match_rate" in report:
        body = model_report(report)
    else:
        raise ValueError("unsupported report format")
    return (
        "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        "<title>Agent Quality Lab 评测报告</title>" + STYLE + "</head><body>" + body + "</body></html>"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a JSON evaluation report to standalone HTML")
    parser.add_argument("input", type=Path, help="JSON report path")
    parser.add_argument("--output", "-o", type=Path, help="HTML output path; defaults to input name with .html")
    args = parser.parse_args()
    report = json.loads(args.input.read_text(encoding="utf-8"))
    output = args.output or args.input.with_suffix(".html")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_report(report), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
