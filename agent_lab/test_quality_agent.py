import copy
import unittest
from unittest.mock import patch

from agent_lab.evaluate import evaluate
from agent_lab.quality_agent import QualityAgent, TOOL_FUNCTIONS


BATCH = {
    "batch_id": "test",
    "version": "v1",
    "records": [{"sample_id": "a", "text": "good", "label": "positive", "source_version": "v1"}],
}


class QualityAgentTests(unittest.TestCase):
    def test_submit_snapshots_input_and_is_idempotent(self):
        agent = QualityAgent()
        supplied = copy.deepcopy(BATCH)
        first = agent.submit(supplied)
        supplied["records"][0]["label"] = "negative"
        self.assertEqual(agent.process(first.task_id).issues, [])
        self.assertIs(first, agent.submit(BATCH))

    def test_retry_exhaustion_is_visible(self):
        agent = QualityAgent(max_attempts=1)
        task = agent.submit(BATCH)
        result = agent.process(task.task_id, fail_once_at="check_schema")
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.attempts, 1)
        self.assertIn("injected transient failure", result.error)

    def test_bad_batch_is_rejected_before_queueing(self):
        with self.assertRaises(ValueError):
            QualityAgent().submit({"batch_id": "x", "version": "v1", "records": [1]})

    def test_planner_cannot_skip_checks(self):
        agent = QualityAgent(max_attempts=1, planner=lambda _: "finish")
        task = agent.submit(BATCH)
        self.assertEqual(agent.process(task.task_id).status, "failed")
        self.assertIn("before all quality checks", task.error)

    def test_planner_cannot_call_unknown_tool(self):
        agent = QualityAgent(max_attempts=1, planner=lambda _: "delete_records")
        task = agent.submit(BATCH)
        self.assertEqual(agent.process(task.task_id).status, "failed")
        self.assertIn("unknown tool", task.error)

    def test_regression_suite(self):
        report = evaluate()
        self.assertEqual(report["pass_rate"], 1.0, report["results"])

    def test_evaluation_catches_missed_data_quality_issue(self):
        with patch.dict(TOOL_FUNCTIONS, {"check_versions": lambda _: []}):
            report = evaluate()
        self.assertLess(report["category_pass_rate"]["data_quality"], 1.0)

    def test_evaluation_catches_wrong_result(self):
        with patch.dict(TOOL_FUNCTIONS, {"check_labels": lambda _: []}):
            report = evaluate()
        self.assertLess(report["category_pass_rate"]["result_correctness"], 1.0)


if __name__ == "__main__":
    unittest.main()
