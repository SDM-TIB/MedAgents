"""One fully local question through the real child process and a fake model."""

import functools
import json
import operator
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from step3.tests import synthetic
from step5.s2_generation import generate as g


def test_local_chat(tmp_path, monkeypatch):
    if not (g.config.SANDBOX_PYTHON_ENV / "bin/python").exists():
        pytest.skip("Step 3 sandbox unavailable")
    fixture = synthetic.build(tmp_path / "data")
    ids = functools.reduce(operator.iadd, fixture["page_ids"].values(), [])
    calls = []

    class Endpoint(BaseHTTPRequestHandler):
        def do_POST(self):
            calls.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            if len(calls) == 1:
                msg = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "r",
                            "type": "function",
                            "function": {
                                "name": "bash",
                                "arguments": json.dumps(
                                    {"command": "cat .agents/skills/writing-for-experts/SKILL.md"}
                                ),
                            },
                        }
                    ],
                }
            else:
                msg = {"role": "assistant", "content": '{"status":"insufficient","claims":[]}'}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [{"message": msg, "finish_reason": "stop"}]}).encode())

    with HTTPServer(("127.0.0.1", 0), Endpoint) as server:
        monkeypatch.setenv("LLM_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
        monkeypatch.setenv("LLM_API_KEY", "synthetic")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            spec = g.loop.RunSpec(
                "fixture",
                tmp_path / "run",
                "s3",
                g.configure("astra", "chat"),
                g.config.load_budget(),
                skills_mode="auto",
                skills_dir=g.SKILLS,
                corpus_path=fixture["db"],
            )
            spec.budget["wall_clock_s"] = 20
            q = {
                "question_id": "example",
                "audience": "patient",
                "question": "Example?",
                "reference": "SECRET_REFERENCE",
            }

            def search(query, k):
                return [{"page_id": p, "score": 1.0} for p in (ids * 2)[:k]]

            result = g.TestRun(spec, q, search).execute()
        finally:
            server.shutdown()
            thread.join()
    assert result["status"] == "insufficient", result.get("error")
    assert len(calls) == 2 and calls[0]["reasoning_effort"] == "low"
    assert "SECRET_REFERENCE" not in json.dumps(calls)
    assert len(calls[0]["messages"][1]["content"]) == 4
    assert "writing-for-experts" in calls[1]["messages"][-1]["content"]
