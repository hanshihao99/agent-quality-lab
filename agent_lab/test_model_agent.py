import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from unittest.mock import patch

import httpx
from openai import OpenAI

from agent_lab.eval_model import MockResponses, deepseek_agent, evaluate, keys
from agent_lab.api_proxy import OllamaProxyHandler
from agent_lab.local_agent import OllamaQualityAgent
from agent_lab.model_agent import ModelQualityAgent, integrity_findings


BATCH = {
    "batch_id": "sdk-contract",
    "version": "v1",
    "records": [{"sample_id": "x", "text": "服务很好", "label": "positive", "source_version": "v1"}],
}


class ModelAgentTests(unittest.TestCase):
    def test_local_api_proxy_requires_key_and_forwards_responses(self):
        handler = type("TestHandler", (OllamaProxyHandler,), {
            "api_key": "local-test-key", "ollama_url": "http://127.0.0.1:11434",
            "log_message": lambda self, *_: None,
        })
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}/v1/responses"
        try:
            with self.assertRaises(HTTPError) as error:
                urlopen(Request(url, data=b"{}", method="POST"))
            self.assertEqual(error.exception.code, 401)

            class UpstreamResponse:
                status = 200

                def __enter__(self):
                    return self

                def __exit__(self, *_):
                    pass

                def read(self):
                    return b'{"output":[]}'

            with patch("agent_lab.api_proxy.urlopen", return_value=UpstreamResponse()) as upstream:
                request = Request(url, data=b'{"model":"deepseek-r1:8b"}', method="POST",
                                  headers={"Authorization": "Bearer local-test-key"})
                with urlopen(request) as response:
                    self.assertEqual(json.load(response), {"output": []})
                self.assertEqual(upstream.call_args.args[0].full_url,
                                 "http://127.0.0.1:11434/v1/responses")
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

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

    def test_local_key_mode_uses_responses_api_and_orchestrated_tools(self):
        requests = []

        def handler(request):
            self.assertEqual(request.url.path, "/v1/responses")
            self.assertEqual(request.headers["authorization"], "Bearer local-test-key")
            requests.append(json.loads(request.content))
            return httpx.Response(200, json={
                "id": "resp_local", "object": "response", "created_at": 1,
                "model": "deepseek-r1:8b", "status": "completed",
                "output": [{"id": "msg_local", "type": "message", "role": "assistant", "status": "completed",
                            "content": [{"type": "output_text", "text": '{"mismatches":[]}',
                                         "annotations": []}]}],
                "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
            })

        client = OpenAI(api_key="local-test-key", base_url="http://127.0.0.1:8765/v1",
                        http_client=httpx.Client(transport=httpx.MockTransport(handler)))
        with patch("openai.OpenAI", return_value=client):
            agent = deepseek_agent("deepseek-r1:8b", "local-test-key", "http://127.0.0.1:8765/v1")
        run = agent.run(BATCH)
        self.assertEqual(run.status, "succeeded", run.error)
        self.assertEqual(run.verdict, "pass")
        self.assertTrue(all(item["source"] == "orchestrator" for item in run.trace))
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0]["text"]["format"]["type"], "json_schema")
        self.assertEqual(requests[0]["max_output_tokens"], 1536)
        self.assertNotIn("tools", requests[0])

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
        self.assertEqual(report["case_count"], 13)
        self.assertEqual(report["cases"][0]["input_batch"], cases[0]["batch"])
        mixed = next(row for row in report["cases"] if row["case"] == "version_and_label_conflict")
        self.assertEqual(mixed["rule_findings"], [["version_mismatch", "j1"]])
        self.assertEqual(mixed["model_findings"], [["label_mismatch", "j1"]])
        self.assertEqual(len(mixed["issue_evidence"]), 2)
        self.assertEqual({item["source"] for item in mixed["issue_evidence"]}, {"model"})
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

    def test_gold_cases_have_consistent_integrity_expectations(self):
        from agent_lab.eval_model import DATASET, INTEGRITY_CODES

        cases = json.loads(DATASET.read_text(encoding="utf-8"))
        self.assertEqual(len({case["name"] for case in cases}), len(cases))
        self.assertEqual(len({case["batch"]["batch_id"] for case in cases}), len(cases))
        for case in cases:
            with self.subTest(case=case["name"]):
                expected = keys(case["expected_issues"])
                integrity = keys(integrity_findings(case["batch"]))
                self.assertEqual({item: count for item, count in expected.items()
                                  if item[0] in INTEGRITY_CODES}, dict(integrity))
                sample_ids = {row.get("sample_id") for row in case["batch"]["records"]}
                self.assertTrue(all(sample_id in sample_ids for _, sample_id in expected))

    def test_local_report_attributes_rule_and_model_evidence(self):
        from agent_lab.eval_model import DATASET

        case = next(case for case in json.loads(DATASET.read_text(encoding="utf-8"))
                    if case["name"] == "version_and_label_conflict")
        agent = OllamaQualityAgent(transport=lambda _: {
            "message": {"content": '{"mismatches":[{"sample_id":"j1","reason":"评论称无法使用，与正面标签矛盾"}]}'},
            "prompt_eval_count": 10, "eval_count": 5,
        })
        row = evaluate("local-test", cases=[case], agent=agent)["cases"][0]
        self.assertEqual({item["source"] for item in row["issue_evidence"]}, {"program_rule", "model"})
        semantic = next(item for item in row["issue_evidence"] if item["code"] == "label_mismatch")
        self.assertEqual(semantic["model_reason"], "评论称无法使用，与正面标签矛盾")

    def test_missing_tools_are_a_failed_run(self):
        response = SimpleNamespace(status="completed", output=[], output_text='{"verdict":"pass","summary":"ok","issues":[]}', usage=None)
        client = SimpleNamespace(responses=SimpleNamespace(create=lambda **_: response))
        run = ModelQualityAgent(client=client).run(BATCH)
        self.assertEqual(run.status, "failed")
        self.assertIn("before using both tools", run.error)


if __name__ == "__main__":
    unittest.main()
