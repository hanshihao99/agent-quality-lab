import json
import unittest
from types import SimpleNamespace

import httpx
from openai import OpenAI

from agent_lab.eval_model import MockResponses, deepseek_agent, evaluate
from agent_lab.model_agent import ModelQualityAgent


BATCH = {
    "batch_id": "sdk-contract",
    "version": "v1",
    "records": [{"sample_id": "x", "text": "服务很好", "label": "positive", "source_version": "v1"}],
}


class ModelAgentTests(unittest.TestCase):
    def test_deepseek_responses_round_trip(self):
        requests = []

        def handler(request):
            self.assertEqual(str(request.url), "https://api.deepseek.com/responses")
            self.assertEqual(request.headers["authorization"], "Bearer test-deepseek-key")
            body = json.loads(request.content)
            requests.append(body)
            if len(requests) == 1:
                output = [
                    {"id": f"fc_{name}", "type": "function_call", "name": name,
                     "arguments": "{}", "call_id": f"call_{name}", "status": "completed"}
                    for name in ("get_records", "check_integrity")
                ]
            else:
                output = [{"id": "msg_1", "type": "message", "role": "assistant", "status": "completed",
                           "content": [{"type": "output_text", "text": '{"verdict":"pass","summary":"ok","issues":[]}',
                                        "annotations": []}]}]
            return httpx.Response(200, json={
                "id": f"resp_{len(requests)}", "object": "response", "created_at": 1,
                "model": "deepseek-flash", "status": "completed", "output": output,
                "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
            })

        client = OpenAI(api_key="test-deepseek-key", base_url="https://api.deepseek.com",
                        http_client=httpx.Client(transport=httpx.MockTransport(handler)))
        agent = deepseek_agent("deepseek-flash", "test-deepseek-key")
        agent.client = client
        run = agent.run(BATCH)
        self.assertEqual(run.status, "succeeded", run.error)
        self.assertEqual([item["tool"] for item in run.trace], ["get_records", "check_integrity"])
        self.assertEqual((run.input_tokens, run.output_tokens), (20, 10))
        self.assertEqual(len(requests), 2)
        self.assertEqual(requests[0]["model"], "deepseek-flash")
        self.assertNotIn("strict", requests[0]["tools"][0])
        self.assertNotIn("strict", requests[0]["text"]["format"])
        self.assertEqual(len([item for item in requests[1]["input"]
                              if item.get("type") == "function_call_output"]), 2)

    def test_official_sdk_sends_tool_outputs_to_responses_api(self):
        requests = []

        def handler(request):
            self.assertEqual(request.url.path, "/v1/responses")
            body = json.loads(request.content)
            requests.append(body)
            if len(requests) == 1:
                output = [
                    {"id": "fc_1", "type": "function_call", "name": name, "arguments": "{}",
                     "call_id": f"call_{name}", "status": "completed"}
                    for name in ("get_records", "check_integrity")
                ]
            else:
                output = [{"id": "msg_1", "type": "message", "role": "assistant", "status": "completed",
                           "content": [{"type": "output_text", "text": '{"verdict":"pass","summary":"ok","issues":[]}',
                                        "annotations": []}]}]
            return httpx.Response(200, json={
                "id": f"resp_{len(requests)}", "object": "response", "created_at": 1,
                "model": "gpt-6-luna", "status": "completed", "output": output,
                "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
            })

        client = OpenAI(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(handler)))
        run = ModelQualityAgent(client=client).run(BATCH)
        self.assertEqual(run.status, "succeeded", run.error)
        self.assertEqual([x["tool"] for x in run.trace], ["get_records", "check_integrity"])
        self.assertEqual((run.input_tokens, run.output_tokens), (20, 10))
        self.assertEqual(len(requests), 2)
        self.assertEqual(len([x for x in requests[1]["input"] if x.get("type") == "function_call_output"]), 2)
        self.assertEqual(requests[0]["model"], "gpt-6-luna")
        self.assertEqual(requests[0]["text"]["format"]["type"], "json_schema")

    def test_mock_harness_runs_all_gold_cases(self):
        from agent_lab.eval_model import DATASET

        cases = json.loads(DATASET.read_text(encoding="utf-8"))
        gold = {case["batch"]["batch_id"]: case["expected_issues"] for case in cases}
        client = SimpleNamespace(responses=MockResponses(gold))
        report = evaluate("mock-model", client=client, cases=cases)
        self.assertEqual(report["case_count"], 5)
        self.assertEqual(report["exact_match_rate"], 1.0)
        self.assertEqual(report["integrity_oracle_rate"], 1.0)

    def test_evaluation_detects_wrong_model_findings(self):
        from agent_lab.eval_model import DATASET

        cases = json.loads(DATASET.read_text(encoding="utf-8"))
        wrong_gold = {case["batch"]["batch_id"]: [] for case in cases}
        client = SimpleNamespace(responses=MockResponses(wrong_gold))
        report = evaluate("wrong-model", client=client, cases=cases)
        self.assertLess(report["exact_match_rate"], 1.0)
        self.assertLess(report["issue_recall"], 1.0)

    def test_missing_tools_are_a_failed_run(self):
        response = SimpleNamespace(status="completed", output=[], output_text='{"verdict":"pass","summary":"ok","issues":[]}', usage=None)
        client = SimpleNamespace(responses=SimpleNamespace(create=lambda **_: response))
        run = ModelQualityAgent(client=client).run(BATCH)
        self.assertEqual(run.status, "failed")
        self.assertIn("before using both tools", run.error)


if __name__ == "__main__":
    unittest.main()
