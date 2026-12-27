"""Explain findings using observable input values, without inventing model reasoning."""

from __future__ import annotations

from typing import Any


FIELD_NAMES = {
    "sample_id": "样本 ID",
    "text": "评论文本",
    "label": "情绪标签",
    "source_version": "来源版本",
}
LABEL_NAMES = {"positive": "正面", "negative": "负面"}


def matching_records(batch: dict, sample_id: str) -> list[dict]:
    return [
        row for position, row in enumerate(batch["records"])
        if str(row.get("sample_id", f"row:{position}")) == sample_id
    ]


def evidence_for_issue(code: str, sample_id: str, batch: dict | None) -> str:
    if batch is None:
        return "报告未包含可核对的输入记录。"
    records = matching_records(batch, sample_id)
    if not records:
        return "输入记录中找不到这个样本 ID，请复核检出结果。"
    if code == "missing_field":
        missing = {
            FIELD_NAMES[key] for row in records for key in FIELD_NAMES
            if key not in row or row[key] is None or row[key] == ""
        }
        return "以下必填字段缺失或为空：" + "、".join(sorted(missing)) + "。" if missing else "未找到缺失字段，请复核检出结果。"
    if code == "duplicate_id":
        return f"本批次样本 ID“{sample_id}”出现 {len(records)} 次。"
    if code == "version_mismatch":
        version = str(batch["version"])
        actual = sorted({str(row["source_version"]) for row in records
                         if row.get("source_version") not in (None, "", batch["version"])})
        if actual:
            return f"批次版本是“{version}”，该样本的来源版本是“{'、'.join(actual)}”。"
        return f"批次版本是“{version}”；未找到不同的来源版本，请复核检出结果。"
    if code == "label_mismatch":
        observations = [
            f"评论原文：“{row.get('text') or '（缺失）'}”；已有标签：“{LABEL_NAMES.get(row.get('label'), row.get('label') or '（缺失）')}”"
            for row in records
        ]
        return "；".join(observations) + "。该样本被列为情绪标签冲突；报告未记录逐字判断理由。"
    return "请结合输入记录复核这个问题。"
