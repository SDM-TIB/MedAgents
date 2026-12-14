"""Loopback HTTP test double and synthetic Gemma catalogue checks."""

from __future__ import annotations

import base64
import io
import os
import secrets
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

from eval import core, evidence_blind, judge, probe, transport

LOCAL = "gemma-vllm"
RELAY = "gemma-openrouter"


class GemmaRoutes(unittest.TestCase):
    def setUp(self):
        (core.ROOT / "runs").mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=core.ROOT / "runs", prefix="eval-test-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_pinned_catalogue_and_launcher_registry(self):
        transport.verify_gemma_route(LOCAL)
        self.assertEqual(len(transport.GEMMA["files"]), 9)

        def verify(slug):
            item = {
                "id": transport.GEMMA["relay_model"],
                "hugging_face_id": transport.GEMMA["hf_repo"],
                "canonical_slug": slug,
            }
            fake = io.BytesIO(core.canonical({"data": [item]}).encode())
            with patch("urllib.request.OpenerDirector.open", return_value=fake):
                transport.verify_gemma_route(RELAY)

        verify(transport.GEMMA["relay_slug"])
        with self.assertRaisesRegex(ValueError, "catalogue revision"):
            verify("unknown")
        with patch.dict(transport.GEMMA, hf_sha="0" * 40), self.assertRaisesRegex(ValueError, "revision"):
            transport.profile(RELAY)
        with (
            patch.dict(transport.GEMMA, checkpoint_registry_sha256="0" * 64),
            self.assertRaisesRegex(ValueError, "registry"),
        ):
            transport.verify_gemma_route(LOCAL)

    def test_route_equivalence_and_image_bytes(self):
        binary = probe.shape()
        original = judge.payload(
            evidence_blind.EVIDENCE,
            {"invented": True},
            evidence_blind.EVIDENCE_SCHEMA,
            [("P1", "image/png", binary)],
        )
        direct = core.loads(original)
        relayed = core.loads(transport.wire_body(original, RELAY))
        self.assertFalse(relayed["reasoning"]["enabled"])
        self.assertEqual(
            relayed["provider"],
            {
                "only": ["coreweave/bf16"],
                "require_parameters": True,
                "allow_fallbacks": False,
                "data_collection": "deny",
            },
        )
        for provider in ("openrouter", RELAY, LOCAL):
            body = core.loads(transport.wire_body(original, provider))
            self.assertEqual(
                body["messages"][0]["content"], direct["systemInstruction"]["parts"][0]["text"]
            )
            self.assertEqual(body["messages"], relayed["messages"])
            self.assertEqual(body["seed"], core.SEED)
            self.assertEqual(
                body["response_format"]["json_schema"]["schema"], evidence_blind.EVIDENCE_SCHEMA
            )
            self.assertTrue(body["response_format"]["json_schema"]["strict"])
            self.assertIn(core.canonical(evidence_blind.EVIDENCE_SCHEMA), body["messages"][0]["content"])
            self.assertEqual(
                base64.b64decode(body["messages"][1]["content"][-1]["image_url"]["url"].split(",")[1]),
                binary,
            )

    def test_authenticated_loopback_vision_no_redirect_no_proxy_and_no_secret_in_files(self):
        token = secrets.token_urlsafe(32)
        requests = []
        candidate = {
            "assessments": [
                {
                    "id": "C1.1",
                    "reason": "Visible triangle",
                    "verdict": "supported",
                    "regions": [
                        {
                            "image": "P1",
                            "detail": "Blue triangle",
                            "x0": 250,
                            "x1": 750,
                            "y0": 250,
                            "y1": 750,
                        }
                    ],
                }
            ]
        }

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = core.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.path, self.headers.get("Authorization") == "Bearer " + token, body))
                if len(requests) > 1:
                    self.send_response(307)
                    self.send_header("Location", "/v1/another-endpoint")
                    self.end_headers()
                    return
                self.send_response(200)
                response = {
                    "model": body["model"],
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"content": core.canonical(candidate), "reasoning": "MUST_DROP"},
                        }
                    ],
                    "private": token,
                }
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(core.canonical(response).encode())

        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
            thread.start()
            try:
                env = {
                    "CARDIOCITE_JUDGE_PORT": str(server.server_port),
                    "CARDIOCITE_JUDGE_API_KEY": token,
                    "HTTP_PROXY": "http://127.0.0.1:1",
                    "http_proxy": "http://127.0.0.1:1",
                    "NO_PROXY": "",
                    "no_proxy": "",
                }
                path = self.root / "raw.jsonl"
                with patch.dict(os.environ, env), judge.Judge(path, max_calls=2, provider=LOCAL) as client:
                    result = probe.exercises(client, probe.shape(), False)
                    self.assertTrue(result["checks"]["visible_triangle"])
                    with self.assertRaisesRegex(judge.JudgeFailure, "http_307"):
                        client("check", "Verify", {}, judge.record(ok=judge.BOOL))
            finally:
                server.shutdown()
                thread.join(5)
        self.assertEqual(len(requests), 2)
        route, auth, request = requests[0]
        self.assertTrue(auth)
        self.assertEqual(route, "/v1/chat/completions")
        self.assertEqual(request["model"], transport.GEMMA["served_model_name"])
        self.assertFalse(request["chat_template_kwargs"]["enable_thinking"])
        self.assertFalse(request["include_reasoning"])
        self.assertFalse(request["stream"])
        self.assertNotIn("provider", request)
        self.assertNotIn(token, path.read_text())
        self.assertNotIn("MUST_DROP", path.read_text())
        self.assertEqual(core.rows(path)[0]["upstream"], "private-vllm")

    def test_refuse_nonlocal_ports_empty_token_and_wrong_revision(self):
        for port in ("", "0", "65536", "-1", "8000/example", "8000@elsewhere", "0080"):
            with patch.dict(os.environ, CARDIOCITE_JUDGE_PORT=port), self.assertRaises(ValueError):
                transport.local_url()
        with patch.dict(os.environ, CARDIOCITE_JUDGE_API_KEY=""), self.assertRaises(ValueError):
            transport.credentials(LOCAL)
        for provider, reason, model, upstream, finish in [
            (LOCAL, "revision_mismatch", "other", "private-vllm", "stop"),
            (RELAY, "wrong_upstream", transport.GEMMA["relay_model"], "Elsewhere", "stop"),
            (RELAY, "interrupted_candidate", transport.GEMMA["relay_model"], "CoreWeave", "length"),
        ]:
            reply = {
                "model": model,
                "provider": upstream,
                "choices": [
                    {"finish_reason": finish, "message": {"content": '{"ok":true}', "reasoning": "hidden"}}
                ],
            }
            with (
                patch.object(judge, "credentials", return_value="synthetic"),
                patch.object(transport, "_post", return_value=reply) as post,
                judge.Judge(self.root / reason, max_calls=2, provider=provider) as client,
                self.assertRaisesRegex(judge.JudgeFailure, reason),
            ):
                client("test", "Check", {}, judge.record(ok=judge.BOOL))
            self.assertEqual(post.call_count, 1)
            self.assertEqual(core.rows(self.root / reason)[0]["finish_status"], finish)

    def test_embedded_rejection_cannot_override_a_delivered_candidate(self):
        for code in (402, 429, 503):
            with self.assertRaisesRegex(judge.JudgeFailure, f"http_{code}"):
                transport.chat_response({"error": {"code": code}})
            raw = {
                "error": {"code": code},
                "choices": [{"finish_reason": "stop", "message": {"content": "{}"}}],
            }
            self.assertEqual(judge.candidate_text(transport.chat_response(raw)), "{}")

    def test_never_journal_an_echoed_credential(self):
        token = secrets.token_urlsafe(32)
        path = self.root / "raw.jsonl"
        reply = {
            "model": transport.GEMMA["served_model_name"],
            "choices": [
                {"finish_reason": "stop", "message": {"content": core.canonical({"value": token})}}
            ],
        }
        with (
            patch.dict(os.environ, CARDIOCITE_JUDGE_API_KEY=token),
            patch.object(transport, "_post", return_value=reply),
            judge.Judge(path, max_calls=1, provider=LOCAL) as client,
            self.assertRaisesRegex(judge.JudgeFailure, "credential_echo"),
        ):
            client("check", "Return the label", {}, judge.record(value=judge.TEXT))
        self.assertNotIn(token, path.read_text())
        self.assertIsNone(core.rows(path)[0]["candidate"])
