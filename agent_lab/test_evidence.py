import unittest

from agent_lab.evidence import evidence_for_issue


class EvidenceTests(unittest.TestCase):
    def test_rule_and_model_evidence_uses_input_values(self):
        batch = {"version": "v2", "records": [
            {"sample_id": "j1", "text": "收到的是坏的，根本无法使用。",
             "label": "positive", "source_version": "v1"},
            {"sample_id": "j1", "text": "收到的是坏的，根本无法使用。",
             "label": "positive", "source_version": "v2"},
            {"sample_id": "j2", "text": "正常送达", "source_version": "v2"},
        ]}
        self.assertIn("出现 2 次", evidence_for_issue("duplicate_id", "j1", batch))
        self.assertIn("来源版本是“v1”", evidence_for_issue("version_mismatch", "j1", batch))
        self.assertIn("情绪标签", evidence_for_issue("missing_field", "j2", batch))
        semantic = evidence_for_issue("label_mismatch", "j1", batch)
        self.assertIn("收到的是坏的", semantic)
        self.assertIn("已有标签：“正面”", semantic)
        self.assertIn("未记录逐字判断理由", semantic)


if __name__ == "__main__":
    unittest.main()
