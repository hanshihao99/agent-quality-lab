import unittest
import hashlib

from agent_lab.report_html import render_report
from agent_lab.eval_model import DATASET


class HtmlReportTests(unittest.TestCase):
    def test_model_report_escapes_untrusted_values(self):
        report = {
            "mode": "local", "model": "<script>alert(1)</script>", "case_count": 1,
            "success_rate": 1, "first_pass_success_rate": 1, "exact_match_rate": 1,
            "issue_precision": 1, "issue_recall": 1, "retry_count": 0,
            "tool_execution_mode": "orchestrator", "latency_ms": {"median": 1000, "p95": 1000},
            "cases": [{"case": "<bad>", "status": "succeeded", "exact_match": True,
                       "expected": [], "predicted": [], "latency_ms": 1000}],
        }
        output = render_report(report)
        self.assertIn("&lt;script&gt;", output)
        self.assertIn("&lt;bad&gt;", output)
        self.assertNotIn("<script>alert(1)</script>", output)
        self.assertIn("工具由程序编排", output)
        self.assertIn("如何阅读这份报告", output)

    def test_model_report_explains_expected_and_detected_issues(self):
        report = {
            "model": "local-model", "case_count": 1, "success_rate": 1,
            "exact_match_rate": 1, "issue_precision": 1, "issue_recall": 1,
            "latency_ms": {"median": 1000, "p95": 1000},
            "cases": [{"case": "semantic_label_mismatch", "status": "succeeded",
                       "exact_match": True, "expected": [["label_mismatch", "c1"]],
                       "predicted": [["label_mismatch", "c1"]], "latency_ms": 1000}],
        }
        output = render_report(report)
        self.assertIn("评论情绪与标签相反", output)
        self.assertIn("人工预期", output)
        self.assertIn("实际检出", output)
        self.assertIn("评论情绪与标签冲突 · 样本 c1", output)

    def test_model_report_shows_verified_input_records(self):
        report = {
            "model": "local-model", "case_count": 1, "success_rate": 1,
            "exact_match_rate": 1, "issue_precision": 1, "issue_recall": 1,
            "latency_ms": {"median": 1000, "p95": 1000},
            "dataset_sha256": hashlib.sha256(DATASET.read_bytes()).hexdigest(),
            "cases": [{"case": "clean_reviews", "status": "succeeded", "exact_match": True,
                       "expected": [], "predicted": [], "latency_ms": 1000}],
        }
        output = render_report(report)
        self.assertIn("物流很快，包装完好，非常满意。", output)
        self.assertIn("商品破损，客服也没有解决。", output)
        self.assertIn("已检查输入记录但未发现问题", output)

    def test_report_separates_rule_and_model_findings(self):
        report = {
            "model": "local-model", "case_count": 1, "success_rate": 1,
            "exact_match_rate": 1, "issue_precision": 1, "issue_recall": 1,
            "tool_execution_mode": "orchestrator",
            "latency_ms": {"median": 1000, "p95": 1000},
            "cases": [{"case": "version_and_label_conflict", "status": "succeeded",
                       "exact_match": True, "expected": [["label_mismatch", "j1"], ["version_mismatch", "j1"]],
                       "predicted": [["label_mismatch", "j1"], ["version_mismatch", "j1"]],
                       "rule_findings": [["version_mismatch", "j1"]],
                       "model_findings": [["label_mismatch", "j1"]], "latency_ms": 1000,
                       "input_batch": {"version": "v2", "records": [
                           {"sample_id": "j1", "text": "坏了", "label": "positive", "source_version": "v1"},
                           {"sample_id": "j2", "text": "很好", "label": "negative", "source_version": "v2"},
                       ]}}],
        }
        output = render_report(report)
        self.assertIn("程序规则检查", output)
        self.assertIn("模型语义判断", output)
        self.assertIn("来源版本不一致 · 样本 j1", output)
        self.assertIn("评论情绪与标签冲突 · 样本 j1", output)
        self.assertIn("批次版本是“v2”", output)
        self.assertIn("评论原文：“坏了”", output)
        self.assertIn(">正面</td>", output)
        self.assertIn(">负面</td>", output)
        self.assertNotIn("label_mismatch", output)
        self.assertNotIn("version_mismatch", output)
        self.assertNotIn("positive", output)
        self.assertNotIn("negative", output)

    def test_review_text_is_escaped_in_issue_evidence(self):
        report = {
            "model": "local-model", "case_count": 1, "success_rate": 1,
            "exact_match_rate": 1, "issue_precision": 1, "issue_recall": 1,
            "tool_execution_mode": "orchestrator",
            "latency_ms": {"median": 1000, "p95": 1000},
            "cases": [{"case": "sample", "status": "succeeded", "exact_match": True,
                       "expected": [["label_mismatch", "x"]],
                       "predicted": [["label_mismatch", "x"]],
                       "issue_evidence": [{"code": "label_mismatch", "sample_id": "x",
                                           "evidence": "评论原文：<script>alert(1)</script>",
                                           "model_reason": "<b>负面评论</b>与positive标签矛盾"}],
                       "input_batch": {"version": "v1", "records": [{"sample_id": "x",
                           "text": "<script>alert(1)</script>", "label": "positive",
                           "source_version": "v1"}]}, "latency_ms": 1000}],
        }
        output = render_report(report)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", output)
        self.assertNotIn("<script>alert(1)</script>", output)
        self.assertIn("模型给出的理由：&lt;b&gt;负面评论&lt;/b&gt;与正面标签矛盾", output)
        self.assertNotIn("<b>负面评论</b>", output)
        self.assertNotIn("positive", output)

    def test_offline_report_has_checks(self):
        report = {"passed_checks": 1, "checks": 1, "pass_rate": 1,
                  "issue_precision": 1, "issue_recall": 1, "task_completion_rate": 1,
                  "latency_ms": {"p95": 1}, "results": [{"case": "clean",
                  "passed": {"task_state": True}, "actual_issues": []}]}
        output = render_report(report)
        self.assertIn("确定性离线评测报告", output)
        self.assertIn("任务状态", output)


if __name__ == "__main__":
    unittest.main()
