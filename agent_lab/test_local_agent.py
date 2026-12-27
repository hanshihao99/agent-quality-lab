import json
import unittest

from agent_lab.local_agent import OllamaQualityAgent, OllamaToolCallingAgent


BATCH = {
    "batch_id": "local-test",
    "version": "v1",
    "records": [{"sample_id": "a", "text": "质量很好", "label": "positive", "source_version": "v1"}],
}


class OllamaAgentTests(unittest.TestCase):
    def test_tool_round_trip_and_structured_answer(self):
        payloads = []

        def transport(payload):
            payloads.append(payload)
            if len(payloads) == 1:
                return {"message": {"role": "assistant", "content": "", "tool_calls": [
                    {"type": "function", "function": {"name": "get_records", "arguments": {}}},
                    {"type": "function", "function": {"name": "check_integrity", "arguments": {}}},
                ]}, "prompt_eval_count": 20, "eval_count": 10}
            return {"message": {"role": "assistant", "content": json.dumps({
                "verdict": "pass", "summary": "clean", "issues": []
            })}, "prompt_eval_count": 30, "eval_count": 12}

        result = OllamaToolCallingAgent(transport=transport).run(BATCH)
        self.assertEqual(result.status, "succeeded", result.error)
        self.assertEqual([x["tool"] for x in result.trace], ["get_records", "check_integrity"])
        self.assertEqual((result.input_tokens, result.output_tokens), (50, 22))
        self.assertIn("tools", payloads[0])
        self.assertIn("format", payloads[1])
        self.assertEqual(len([x for x in payloads[1]["messages"] if x["role"] == "tool"]), 2)

    def test_early_answer_is_rejected(self):
        agent = OllamaToolCallingAgent(transport=lambda _: {"message": {"role": "assistant", "content": "{}"}})
        result = agent.run(BATCH)
        self.assertEqual(result.status, "failed")
        self.assertIn("before using both tools", result.error)

    def test_hybrid_local_model_merges_integrity_and_semantic_findings(self):
        dirty = {"batch_id": "local-dirty", "version": "v2", "records": [
            {"sample_id": "x", "text": "服务很差", "label": "positive", "source_version": "v1"}
        ]}

        def transport(payload):
            self.assertIn("format", payload)
            self.assertNotIn("tools", payload)
            return {"message": {"content": '{"mismatches":[{"sample_id":"x","reason":"评论说服务很差，却标为正面"}]}'},
                    "prompt_eval_count": 12, "eval_count": 8}

        result = OllamaQualityAgent(transport=transport).run(dirty)
        self.assertEqual(result.status, "succeeded", result.error)
        self.assertEqual({x["code"] for x in result.issues}, {"version_mismatch", "label_mismatch"})
        self.assertEqual(result.model_reasons["x"], "评论说服务很差，却标为正面")
        self.assertTrue(all(x["source"] == "orchestrator" for x in result.trace))

    def test_hybrid_retries_empty_length_limited_output_once(self):
        calls = []

        def transport(payload):
            calls.append(payload)
            if len(calls) == 1:
                return {"message": {"content": ""}, "done_reason": "length", "eval_count": 2048}
            return {"message": {"content": '{"mismatches":[]}'}, "eval_count": 30}

        result = OllamaQualityAgent(transport=transport).run(BATCH)
        self.assertEqual(result.status, "succeeded", result.error)
        self.assertEqual(result.retries, 1)
        self.assertEqual(result.output_tokens, 2078)
        self.assertEqual(len(result.attempt_errors), 1)
        self.assertEqual([call["options"]["num_predict"] for call in calls], [1536, 2048])

    def test_hybrid_retries_invalid_json_and_rejects_unknown_ids(self):
        calls = []

        def transport(payload):
            calls.append(payload)
            if len(calls) == 1:
                return {"message": {"content": "not json"}, "eval_count": 20}
            return {"message": {"content": '{"mismatches":[{"sample_id":"unknown","reason":"理由"}]}'}, "eval_count": 20}

        result = OllamaQualityAgent(transport=transport).run(BATCH)
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.retries, 1)
        self.assertEqual(len(result.attempt_errors), 2)
        self.assertIn("unknown sample IDs", result.error)

    def test_hybrid_rejects_blank_reason(self):
        agent = OllamaQualityAgent(transport=lambda _: {
            "message": {"content": '{"mismatches":[{"sample_id":"a","reason":"  "}]}'},
        })
        result = agent.run(BATCH)
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.retries, 1)
        self.assertIn("invalid local model answer", result.error)


if __name__ == "__main__":
    unittest.main()
