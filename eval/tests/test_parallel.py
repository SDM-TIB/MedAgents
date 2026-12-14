"""Synthetic concurrent outages and deterministic replay. Never sends remote requests."""

from __future__ import annotations

import io
import signal
import threading
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from eval import core, judge, parallel, probe, transport
from eval.tests import test_p5 as fixtures


class ParallelStudy(unittest.TestCase):
    cli = fixtures.SyntheticStudy.cli

    def setUp(self):
        fixtures.SyntheticStudy.setUp(self)
        self.n = 8
        self.qs = [
            fixtures.item(f"q{i}", f"f{i // 2}", question=f"Triangle {i}", evidence=[self.e])
            for i in range(self.n)
        ]
        self.questions.unlink()
        core.write_rows(self.questions, self.qs)
        lines = self.lock.read_text().splitlines()
        self.lock.write_text(
            "\n".join(
                f"{core.sha(self.questions)}  benchmark/dev.jsonl"
                if "benchmark/dev.jsonl" in line
                else line
                for line in lines
            )
            + "\n"
        )
        core.write_rows(self.responses, [fixtures.arm(question_id=q["question_id"]) for q in self.qs])
        self.other = self.root / "build/right.jsonl"
        core.write_rows(self.other, [fixtures.arm(True, question_id=q["question_id"]) for q in self.qs])

    def score(self, workers=4, max_calls=64, provider="google", fallback=None, path=None):
        optional = ["--fallback-provider", fallback] if fallback else []
        return self.cli(
            "score",
            "--split",
            "dev",
            "--questions",
            self.questions,
            "--responses",
            path or self.responses,
            "--pages",
            self.pages,
            "--live",
            "--workers",
            workers,
            "--max-calls",
            max_calls,
            "--provider",
            provider,
            *optional,
        )

    def preferences(self, a, b, workers):
        return self.cli(
            "compare",
            "--baseline",
            a,
            "--candidate",
            b,
            "--live",
            "--skills",
            "--workers",
            workers,
            "--max-calls",
            30,
        )

    def interrupted(self):
        return [
            p
            for p in (self.root / "runs").iterdir()
            if core.read(p / "manifest.json")["abort"] == "TransportInterrupted"
        ]

    @staticmethod
    def number(body):
        return int(core.loads(core.loads(body)["contents"][0]["parts"][0]["text"])["question"].split()[-1])

    def chat(self, provider, wire, key):
        request = core.loads(wire)
        item = {
            "generationConfig": {"responseJsonSchema": request["response_format"]["json_schema"]["schema"]},
            "contents": [{"parts": request["messages"][1]["content"]}],
        }
        result = self.service(core.canonical(item).encode(), key)
        result["provider"] = {
            "gemma-openrouter": "CoreWeave",
            "gemma-vllm": "private-vllm",
            "openrouter": "Google AI Studio",
        }[provider]
        result["modelVersion"] = request["model"]
        return result

    def test_out_of_order_completed_questions_and_paired_permutations(self):
        baseline = self.score(1)
        first_three = threading.Barrier(3, timeout=10)
        arrived = set()
        lock = threading.Lock()
        later_done = threading.Event()
        order = []
        record = parallel.Pool.record

        def redirected(body, key):
            number = self.number(body)
            with lock:
                first = number not in arrived
                arrived.add(number)
            if first and number < 3:
                first_three.wait()
                if number == 0:
                    self.assertTrue(later_done.wait(10))
            return self.service(body, key)

        def watch(pool, index, entry):
            record(pool, index, entry)
            order.append(index)
            if index == 2:
                later_done.set()

        with (
            patch.object(judge, "request_google", redirected),
            patch.object(parallel.Pool, "record", watch),
        ):
            actual = self.score(3)
        self.assertNotEqual(order[0], 0)
        for name in ("scores.jsonl", "scores.tsv", "summary.json"):
            self.assertEqual((baseline / name).read_bytes(), (actual / name).read_bytes())
        for name in ("question_index", "local_task", "task", "kind", "request_sha256", "wire_sha256"):
            self.assertEqual(*[[r[name] for r in core.rows(p / "raw.jsonl")] for p in (baseline, actual)])
        other = self.score(4, path=self.other)
        serial = self.preferences(baseline, other, 1)
        concurrent = self.preferences(actual, other, 5)
        for name in ("summary.json", "deltas.jsonl", "preferences.jsonl"):
            self.assertEqual((serial / name).read_bytes(), (concurrent / name).read_bytes())
        with patch.object(judge, "credentials", side_effect=AssertionError("offline")):
            self.cli("replay", "--run", actual)
            self.cli("replay", "--run", concurrent)

    def test_simultaneous_rejections_and_one_inflight_success(self):
        barrier = threading.Barrier(4, timeout=10)
        paused = threading.Event()
        original = parallel.Pool.pause

        def observe(pool, reason):
            original(pool, reason)
            paused.set()

        def service(body, key):
            number = self.number(body)
            barrier.wait()
            if number == 0:
                raise judge.JudgeFailure("http_402")
            self.assertTrue(paused.wait(10))
            if number in (1, 2):
                raise judge.JudgeFailure("http_429" if number == 1 else "http_503")
            return self.service(body, key)

        with (
            patch.object(judge, "request_google", service),
            patch.object(parallel.Pool, "pause", observe),
            patch.object(judge.time, "sleep"),
            self.assertRaises(transport.TransportInterrupted),
        ):
            self.score(4)
        (first,) = self.interrupted()
        state = core.read(first / "pause.json")
        self.assertEqual((state["attempts"], state["rejected"]), (4, [[0, 0], [1, 0], [2, 0]]))
        accepted = core.rows(first / "raw.jsonl")[3]
        self.assertIsNone(accepted["error"])
        with self.assertRaisesRegex(ValueError, "registered fallback"):
            self.cli("resume", "--run", first, "--live", "--provider", "openrouter")
        second = self.cli("resume", "--run", first, "--live", "--workers", 2)
        meta = core.read(second / "manifest.json")
        self.assertEqual((meta["logical_run_id"], meta["parameters"]["workers"]), (first.name, 2))
        self.assertEqual(len(self.service.payloads), 2 * self.n)
        self.assertEqual(core.read(second / "summary.json")["judge_calls"], 2 * self.n + 3)
        raw = core.rows(second / "raw.jsonl")
        self.assertEqual({**accepted, "task": 6}, raw[6])
        self.assertEqual([x["task"] for x in raw], list(range(2 * self.n)))
        self.cli("replay", "--run", second)
        with self.assertRaises(FileExistsError):
            self.cli("resume", "--run", first, "--live")

    def test_multiple_continuations_keep_all_prior_attempts_and_global_limit(self):
        with (
            patch.object(judge.time, "sleep"),
            patch.object(judge, "request_google", side_effect=judge.JudgeFailure("http_503")),
        ):
            with self.assertRaises(transport.TransportInterrupted):
                self.score(1, max_calls=4)
            (first,) = self.interrupted()
            with self.assertRaises(transport.TransportInterrupted):
                self.cli("resume", "--run", first, "--live")
        (second,) = set(self.interrupted()) - {first}
        self.assertEqual(len(core.rows(second / "raw.jsonl")[0]["attempts"]), 4)
        self.assertEqual(core.read(second / "manifest.json")["logical_run_id"], first.name)
        with self.assertRaisesRegex(ValueError, "limit exhausted"):
            self.cli("resume", "--run", second, "--live")
        capped = self.score(8, max_calls=6)
        self.assertEqual(core.read(capped / "summary.json")["judge_calls"], 6)
        self.assertEqual(len(self.service.payloads), 6)
        self.assertFalse(core.read(capped / "summary.json")["complete_judgments"])
        self.cli("replay", "--run", capped)

    def test_controlled_stop_drains_inflight_and_cannot_authorize_switch(self):
        stop = signal.getsignal(signal.SIGTERM)
        done = threading.Event()

        def pause(body, key):
            if not done.is_set():
                done.set()
                callback = signal.getsignal(signal.SIGTERM)
                self.assertIsInstance(callback.__self__, parallel.Pool)
                callback(signal.SIGTERM, None)
            return self.service(body, key)

        with (
            patch.object(judge, "request_google", pause),
            self.assertRaises(transport.TransportInterrupted),
        ):
            self.score(3, fallback="openrouter")
        (first,) = self.interrupted()
        self.assertIs(signal.getsignal(signal.SIGTERM), stop)
        state = core.read(first / "pause.json")
        self.assertEqual((state["reason"], state["rejected"]), ("operator_pause", []))
        self.assertTrue(all(r["candidate"] for r in core.rows(first / "raw.jsonl")))
        with self.assertRaisesRegex(ValueError, "explicit outage"):
            self.cli("resume", "--run", first, "--live", "--provider", "openrouter")
        second = self.cli("resume", "--run", first, "--live")
        self.assertEqual(len(self.service.payloads), self.n * 2)
        self.cli("replay", "--run", second)

    def test_registered_gemma_fallback_reuses_delivered_tasks_and_tracks_assignment(self):
        hosted = []
        local = []

        def relay(body, key):
            hosted.append(core.loads(body))
            if len(hosted) == 4:
                raise judge.JudgeFailure("http_402")
            return self.chat("gemma-openrouter", body, key)

        def private(body, key):
            local.append(core.loads(body))
            return self.chat("gemma-vllm", body, key)

        with (
            patch.object(parallel, "verify_gemma_route"),
            patch.object(judge, "request_openrouter", relay),
            self.assertRaises(transport.TransportInterrupted),
        ):
            self.score(1, provider="gemma-openrouter", fallback="gemma-vllm")
        (first,) = self.interrupted()
        with self.assertRaisesRegex(ValueError, "registered fallback"):
            self.cli("resume", "--run", first, "--live", "--provider", "google")
        with patch.object(judge, "request_vllm", private):
            second = self.cli(
                "resume", "--run", first, "--live", "--provider", "gemma-vllm", "--workers", 1
            )
        self.assertEqual(len(hosted) + len(local), self.n * 2 + 1)
        for key in ("messages", "response_format", "seed", "temperature", "max_tokens"):
            self.assertEqual(hosted[-1][key], local[0][key])
        summary = core.read(second / "summary.json")
        handoff = summary["judge_registration"]["judge_switch"]
        self.assertEqual(handoff["pause_sha256"], core.sha(first / "pause.json"))
        self.assertEqual(handoff["reason"], "http_402")
        self.assertEqual(summary["route_sensitivity"]["excluding_fallback"]["questions"], 1)
        self.assertEqual(summary["route_sensitivity"]["by_group"]["mixed"]["questions"], 1)
        self.assertEqual(summary["n"], self.n)
        raw = core.rows(second / "raw.jsonl")
        self.assertEqual([a["provider"] for a in raw[3]["attempts"]], ["gemma-openrouter", "gemma-vllm"])
        self.assertNotEqual(*[a["wire_sha256"] for a in raw[3]["attempts"]])
        self.assertEqual(raw[3]["request_sha256"], core.rows(first / "raw.jsonl")[3]["request_sha256"])
        self.assertEqual(raw[0]["model_version"], transport.GEMMA["relay_model"])
        self.assertEqual(raw[3]["model_version"], transport.GEMMA["served_model_name"])
        self.cli("replay", "--run", second)
        with patch.object(parallel, "verify_gemma_route"), patch.object(judge, "request_openrouter", relay):
            other = self.score(2, provider="gemma-openrouter", fallback="gemma-vllm", path=self.other)
        compared = self.cli("compare", "--baseline", second, "--candidate", other)
        analysis = core.read(compared / "summary.json")
        self.assertEqual(analysis["route_sensitivity"]["excluding_fallback"]["n"], 1)
        self.assertEqual(analysis["correct_delta"]["n"], self.n)
        self.cli("replay", "--run", compared)

    def test_preference_fallback_preserves_permutation_and_ambiguous_failures(self):
        left, right = [self.score(3, fallback="openrouter", path=p) for p in (self.responses, self.other)]
        original = self.preferences(left, right, 1)
        seen = []

        def interrupted(body, key):
            seen.append(body)
            if len(seen) == 1:
                raise judge.JudgeFailure("network_or_json_error")
            if len(seen) == 3:
                raise judge.JudgeFailure("http_402")
            return self.service(body, key)

        with (
            patch.object(judge, "request_google", interrupted),
            self.assertRaises(transport.TransportInterrupted),
        ):
            self.preferences(left, right, 1)
        (first,) = self.interrupted()
        with patch.object(
            judge, "request_openrouter", lambda body, key: self.chat("openrouter", body, key)
        ):
            second = self.cli(
                "resume", "--run", first, "--live", "--provider", "openrouter", "--workers", 5
            )
        ratings = core.rows(second / "preferences.jsonl")
        self.assertEqual(
            [r["candidate_side"] for r in ratings],
            [r["candidate_side"] for r in core.rows(original / "preferences.jsonl")],
        )
        self.assertEqual(ratings[0]["reason"], "judge_error/network_or_json_error")
        self.assertEqual(ratings[1]["judge_group"], "google")
        self.assertEqual(ratings[2]["judge_group"], "openrouter")
        self.assertEqual(core.read(second / "summary.json")["judge_calls"], self.n + 1)
        self.cli("replay", "--run", second)

    def test_registration_and_synthetic_plan_restrictions(self):
        for src, dst in (
            ("gemma-vllm", "gemma-openrouter"),
            ("google", "gemma-vllm"),
            ("gemma-openrouter", "openrouter"),
            ("google", "google"),
        ):
            with self.assertRaises(ValueError):
                transport.registration(src, dst)
        for n in (0, 33):
            with self.assertRaises(ValueError):
                parallel.settings("google", n, 10, live=True)
        plan = self.root / "build/plan.json"
        core.write(
            plan,
            {
                "protocol_sha256": core.sha(core.PROTOCOL),
                "lock_sha256": core.sha(self.lock),
                "judge_provider": "gemma-openrouter",
                "judge_fallback": "gemma-vllm",
                "arms": {"A": core.sha(self.responses)},
                "comparisons": {},
            },
        )
        with self.assertRaisesRegex(ValueError, "registered test judge"):
            core.reserve_test(plan, "A", "score", self.responses, provider="gemma-vllm")
        registration = core.reserve_test(plan, "A", "score", self.responses, provider="gemma-openrouter")
        self.assertEqual(registration["judge_fallback"], "gemma-vllm")

    def test_registered_matrix_score_compare_and_replay_on_temporary_shapes(self):
        test = self.root / "benchmark/test.jsonl"
        core.write_rows(test, self.qs)
        extra = [self.root / "benchmark" / name for name in ("verification.tsv", "evidence.tsv")]
        for path in extra:
            path.write_text("synthetic\n")
        lines = [line for line in self.lock.read_text().splitlines() if not line.endswith("test.jsonl")]
        lines.extend(f"{core.sha(p)}  {p.relative_to(self.root)}" for p in (test, *extra))
        self.lock.write_text("\n".join(lines) + "\n")
        plan = self.root / "build/test-plan.json"
        route = "gemma-openrouter"
        arms = {"off": self.responses, "auto": self.other}
        registered = {
            "judge_provider": route,
            "judge_fallback": "gemma-vllm",
            "lock_sha256": core.sha(self.lock),
            "protocol_sha256": core.sha(core.PROTOCOL),
            "arms": {k: core.sha(path) for k, path in arms.items()},
            "comparisons": {
                name: {"baseline": "off", "candidate": "auto", "skills": name == "preference"}
                for name in ("delta", "preference")
            },
        }
        core.write(plan, registered)

        def fake_relay(body, key):
            return self.chat(route, body, key)

        with (
            patch.object(parallel, "verify_gemma_route"),
            patch.object(judge, "request_openrouter", fake_relay),
        ):
            scored = [
                self.cli(
                    "score",
                    "--split",
                    "test",
                    "--questions",
                    test,
                    "--pages",
                    self.pages,
                    "--responses",
                    path,
                    "--provider",
                    route,
                    "--plan",
                    plan,
                    "--arm",
                    name,
                    "--live",
                    "--max-calls",
                    64,
                )
                for name, path in arms.items()
            ]
            compare = ("compare", "--baseline", scored[0], "--candidate", scored[1])
            before = len(self.service.payloads)
            wrong = self.root / "build/changed-plan.json"
            core.write(wrong, dict(registered, judge_fallback=None))
            with self.assertRaisesRegex(ValueError, "does not match score runs"):
                self.cli(*compare, "--plan", wrong, "--arm", "delta")
            local = self.cli(*compare, "--plan", plan, "--arm", "delta")
            self.assertEqual(len(self.service.payloads), before)
            paired = self.cli(
                *compare,
                "--plan",
                plan,
                "--arm",
                "preference",
                "--skills",
                "--live",
                "--provider",
                route,
                "--max-calls",
                16,
            )
            self.assertEqual(len(self.service.payloads) - before, self.n)
        for run in (*scored, local, paired):
            self.assertEqual(core.read(run / "manifest.json")["version"], "P5-1.3.1")
            self.cli("replay", "--run", run)

    def test_controlled_pause_before_first_admission(self):
        def pause(provider):
            callback = signal.getsignal(signal.SIGINT)
            self.assertTrue(hasattr(callback, "pause_pending"))
            callback(signal.SIGINT, None)

        with (
            patch.object(parallel, "verify_gemma_route", pause),
            self.assertRaises(transport.TransportInterrupted),
        ):
            self.score(2)
        (first,) = self.interrupted()
        self.assertEqual(core.rows(first / "raw.jsonl"), [])
        self.assertEqual(core.read(first / "pause.json")["attempts"], 0)
        final = self.cli("resume", "--run", first, "--live")
        self.assertEqual(core.read(final / "summary.json")["judge_calls"], 2 * self.n)

    def test_bounded_probe_fallback(self):
        args = ["--live", "--provider", "gemma-openrouter", "--fallback-provider", "gemma-vllm"]
        with self.assertRaisesRegex(ValueError, "room for a rejection"):
            probe.main(args)
        with self.assertRaisesRegex(ValueError, "Probe ceiling"):
            probe.main([*args, "--max-calls", "4"])
        with (
            redirect_stdout(io.StringIO()),
            patch.object(parallel, "verify_gemma_route"),
            patch.object(judge, "request_openrouter", side_effect=judge.JudgeFailure("http_402")),
            self.assertRaises(transport.TransportInterrupted),
        ):
            probe.main([*args, "--max-calls", "3"])
        (first,) = self.interrupted()
        with (
            redirect_stdout(io.StringIO()),
            patch.object(judge, "request_vllm", lambda body, key: self.chat("gemma-vllm", body, key)),
        ):
            final = probe.main(["--resume", str(first), "--live", "--provider", "gemma-vllm"])
        result = core.read(final / "summary.json")
        self.assertTrue(result["checks"]["visible_triangle"])
        self.assertEqual(result["judge_calls"], 2)
        self.assertEqual(result["judge_registration"]["judge_switch"]["reason"], "http_402")
        self.assertEqual(len(core.rows(final / "raw.jsonl")), 1)
