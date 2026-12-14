"""Synthetic shapes and service doubles only. No person, external service, or real split."""

from __future__ import annotations

import base64
import csv
import io
import random
import shutil
import subprocess
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw

from eval import (
    ab_skills,
    audience,
    clinician_form,
    core,
    decision,
    evidence_blind,
    judge,
    score,
    stats,
    transport,
)
from eval.__main__ import parser

MODEL = {"model": "qwen4", "model_family": "alibaba-qwen", "model_id": "qwen/qwen4-35b-a3b"}
PAGE = "synthetic-page"
SMALL = {"replicates": 80}
CLAIM = {"text": "The triangle is blue.", "pages": [PAGE]}


def answer(qid="q1", **changes):
    return {"question_id": qid, **MODEL, "status": "answered", "claims": [CLAIM], **changes}


def item(qid="q1", family="f1", **changes):
    return {
        "question_id": qid,
        "audience": "expert",
        "family_id": family,
        "answerable": True,
        "question": "What color is the triangle?",
        "criteria": ["Name its color."],
        "reference": "The reference color is blue.",
        **changes,
    }


def arm(enabled=False, **changes):
    return answer(
        skill_arm="with" if enabled else "without",
        skill_selection="model" if enabled else "none",
        skill="writing-for-experts" if enabled else None,
        evidence_sha256="b" * 64,
        claims_sha256="c" * 64,
        **changes,
    )


def reply(value, revision=core.CONFIG["expected_model_version"]):
    return {
        "modelVersion": revision,
        "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": core.canonical(value)}]}}],
    }


class SyntheticService:
    """A deterministic protocol double for exercising the wire contract."""

    def __init__(self):
        self.payloads, self.override = [], {}

    def __call__(self, body, key):
        data = core.loads(body)
        self.payloads.append(data)
        schema = data["generationConfig"]["responseJsonSchema"]
        fields = schema["properties"]
        supplied = core.loads(data["contents"][0]["parts"][0]["text"])
        first = next(
            k
            for k in ("groups", "criteria", "assessments", "language", "preference", "genuine")
            if k in fields
        )
        if first in self.override:
            return reply(self.override[first])
        if first == "groups":
            result = {
                "exhaustive": True,
                "groups": {k: {"atoms": [v]} for k, v in supplied["statements"].items()} if fields["groups"]["type"] == "object" else [{"id": k, "atoms": [v]} for k, v in supplied["statements"].items()],
                "unlinked": [],
            }
        elif first == "criteria":
            result = {
                "criteria": {k: {"verdict": "met", "reason": "Matches color"} for k in supplied["criteria"]} if fields["criteria"]["type"] == "object" else [
                    {"id": k, "verdict": "met", "reason": "Matches color"} for k in supplied["criteria"]
                ],
                "reason": "All present",
            }
        elif first == "assessments":
            result = {
                "assessments": [
                    {
                        "id": k,
                        "verdict": "supported",
                        "reason": "Visible",
                        "regions": [
                            {
                                "image": "P1",
                                "x0": 100,
                                "y0": 100,
                                "x1": 901,
                                "y1": 901,
                                "detail": "Blue triangle",
                            }
                        ],
                    }
                    for k in supplied["atoms"]
                ]
            }
            if fields["assessments"]["type"] == "object":
                result["assessments"] = {item.pop("id"): item for item in result["assessments"]}
        elif first == "language":
            result = {"language": True, "clarity": True, "framing": True, "reason": "Clear"}
        elif first == "genuine":
            result = {"genuine": True, "reason": "No answer"}
        else:
            result = {"preference": "tie", "reason": "Equal"}
        return reply(result)


class SyntheticStudy(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        build = core.ROOT / "runs"
        build.mkdir(exist_ok=True)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=build, prefix="eval-test-")))
        for mod in (core, score, ab_skills, evidence_blind, clinician_form):
            stack.enter_context(patch.object(mod, "ROOT", self.root))
        stack.enter_context(patch.object(core, "git", return_value="synthetic-revision"))
        stack.enter_context(patch.object(judge, "credentials", return_value="synthetic"))
        self.service = SyntheticService()
        stack.enter_context(patch.object(judge, "request_google", self.service))
        stack.enter_context(
            patch("urllib.request.OpenerDirector.open", side_effect=AssertionError("network"))
        )
        for name in ("benchmark", "corpus", "protocols", "build", "runs"):
            (self.root / name).mkdir()
        binary = self.root / "build/shape.png"
        image = Image.new("RGB", (81, 61), "white")
        ImageDraw.Draw(image).polygon([(8, 54), (40, 6), (72, 54)], fill="blue")
        image.save(binary)
        self.binary = binary
        self.e = {
            "page_id": PAGE,
            "image_sha256": core.sha(binary),
            "image": "build/shape.png",
            "box": [8, 6, 73, 55],
        }
        self.qs = [
            item(evidence=[self.e]),
            item(
                "q2", "f2", answerable=False, criteria=[], reference=None, evidence=[], audience="patient"
            ),
            item("q3", "f2", evidence=[self.e]),
        ]
        self.questions = self.root / "benchmark/dev.jsonl"
        self.responses = self.root / "build/responses.jsonl"
        self.pages = self.root / "corpus/pages.tsv"
        self.lock = self.root / "benchmark/LOCK.sha256"
        core.write_rows(self.questions, self.qs)
        with self.pages.open("w", newline="") as f:
            writer = csv.writer(f, delimiter="\t")
            writer.writerow(
                [
                    "page_id",
                    "doc_id",
                    "image_relpath",
                    "image_sha256",
                    "width_px",
                    "height_px",
                    "page_num",
                    "printed_page",
                    "source_sha256",
                ]
            )
            writer.writerow(
                [PAGE, "d" * 64, self.e["image"], self.e["image_sha256"], 81, 61, 7, "17", "e" * 64]
            )
        for path in ("corpus/families.tsv", "corpus/documents.tsv", "protocols/P1.md"):
            (self.root / path).write_text("synthetic\n")
        entries = [
            f"{core.sha(self.root / path)}  {path}"
            for path in (
                "corpus/families.tsv",
                "corpus/documents.tsv",
                "corpus/pages.tsv",
                "protocols/P1.md",
                "benchmark/dev.jsonl",
            )
        ]
        # Deliberately absent. Reading the held-out input would fail this development test.
        entries.append("0" * 64 + "  benchmark/test.jsonl")
        self.lock.write_text("\n".join(entries) + "\n")

    def cli(self, *args):
        opts = parser().parse_args([str(x) for x in args])
        with redirect_stdout(io.StringIO()):
            return opts.func(opts)

    def cli_score(self, responses):
        return self.cli(
            "score",
            "--split",
            "dev",
            "--questions",
            self.questions,
            "--responses",
            responses,
            "--pages",
            self.pages,
            "--live",
            "--max-calls",
            "18",
        )

    def evaluate(self, response):
        path = self.root / "build" / f"raw-{len(self.service.payloads)}.jsonl"
        with judge.Judge(path, max_calls=20) as j:
            return score.evaluate(self.qs[0], response, evidence_blind.Pages(self.pages), j)

    def test_end_to_end_and_offline_replay(self):
        core.write_rows(
            self.responses,
            [
                answer(elapsed_seconds=3.0, raw_output="PRIVATE", trace="PRIVATE"),
                answer("q2", status="insufficient", claims=[]),
                answer("q3", status="error", error_type="timeout", claims=[]),
            ],
        )
        folder = self.cli_score(self.responses)
        result = core.read(folder / "summary.json")
        self.assertEqual(result["correct"]["estimate"], 2 / 3)
        self.assertEqual(result["correct"]["families"], 2)
        self.assertEqual(result["decision_counts"], {"correct": 2, "abort": 1})
        self.assertEqual(result["elapsed_seconds"]["missing"], 2)
        self.assertEqual(result["judge_calls"], 2)
        scores = core.rows(folder / "scores.jsonl")
        self.assertTrue(scores[0]["correct"] and scores[0]["content_pass"])
        self.assertNotIn("evidence_pass", scores[0])
        self.assertNotIn("strict", scores[0])
        for request in self.service.payloads:
            serialized = core.canonical(request)
            for hidden in ("PRIVATE", "qwen4", PAGE, self.e["image_sha256"], "q1", "skill_arm"):
                self.assertNotIn(hidden, serialized)
        replay = self.cli("replay", "--run", folder)
        self.assertEqual((folder / "scores.tsv").read_bytes(), (replay / "scores.tsv").read_bytes())
        self.assertEqual(len(self.service.payloads), 2)
        (folder / "scores.tsv").write_text("changed")
        with self.assertRaises(ValueError):
            self.cli("replay", "--run", folder)

    def test_missing_duplicate_unassignable_and_bad_formats(self):
        core.write_rows(self.responses, [answer(), answer(), answer("q2", claims=[]), None])
        response_map, _, audit = decision.responses(self.responses, decision.questions(self.questions))
        self.assertEqual(
            [decision.classify(r) for r in response_map.values()], ["duplicate", "format", "missing"]
        )
        self.assertEqual(len(audit), 2)
        self.assertEqual(decision.classify(answer(parse_status="ok_extracted")), "format")
        self.assertEqual(decision.classify(answer(status="error", error_type="render_rejected")), "format")
        self.assertEqual(decision.classify(answer(answer="I am GPT-6.")), "identity_disclosure")
        self.assertEqual(decision.classify(answer(foreign_tool_calls=1)), "protocol_breach")

    def test_criterion_is_not_optional(self):
        self.service.override["criteria"] = {
            "criteria": [],
            "reason": "Missing",
        }
        row = self.evaluate(answer())
        self.assertFalse(row["correct"])
        self.assertIn("content", row["judge_errors"])

    def test_wrong_criterion_fails_correct(self):
        self.service.override["criteria"] = {
            "criteria": {"K1": {"verdict": "wrong", "reason": "Wrong color"}},
            "reason": "Wrong",
        }
        row = self.evaluate(answer(answer="A red triangle."))
        self.assertFalse(row["content_pass"])
        self.assertFalse(row["correct"])

    def test_correct_answer_passes_without_evidence_pass_gate(self):
        row = self.evaluate(answer(claims=[{**CLAIM, "pages": []}]))
        self.assertTrue(row["content_pass"])
        self.assertTrue(row["correct"])
        self.assertNotIn("evidence_pass", row)
        self.assertNotIn("strict", row)

    def test_declared_audience_and_split_paths_must_match(self):
        core.write_rows(self.responses, [answer(audience="patient")])
        with self.assertRaisesRegex(ValueError, "audience mismatch"):
            self.cli_score(self.responses)
        with self.assertRaisesRegex(ValueError, "independently"):
            self.cli_score(self.root / "benchmark/test.jsonl")
        self.assertFalse(self.service.payloads)

    def test_bad_image_or_reference_box(self):
        pages = evidence_blind.Pages(self.pages)
        for changes in (
            {"box": [0, 0, 82, 61]},
            {"box": [0, 0, 0, 5]},
            {"image_sha256": "0" * 64},
            {"image": "../elsewhere.png"},
        ):
            with self.assertRaises(ValueError):
                pages.validate_references({"x": item(evidence=[{**self.e, **changes}])})
        self.binary.write_bytes(b"tampered")
        with self.assertRaises(ValueError):
            pages.load(PAGE)

    def test_original_webp_and_rotated_image(self):
        pages = evidence_blind.Pages(self.pages)
        webp = self.root / "build/shape.webp"
        with Image.open(self.binary) as original:
            original.save(webp, format="WEBP", lossless=True)
            rotated = self.root / "build/rotated.jpg"
            metadata = Image.Exif()
            metadata[274] = 6
            original.save(rotated, format="JPEG", exif=metadata)
        pages.catalogue[PAGE].update(image_relpath="build/shape.webp", image_sha256=core.sha(webp))
        info, data = pages.load(PAGE)
        self.assertEqual(info["mime"], "image/webp")
        self.assertEqual(data, webp.read_bytes())
        pages = evidence_blind.Pages(self.pages)
        pages.catalogue[PAGE].update(image_relpath="build/rotated.jpg", image_sha256=core.sha(rotated))
        with self.assertRaisesRegex(ValueError, "orientation"):
            pages.load(PAGE)

    def test_gaps_and_hidden_answers(self):
        q = self.qs[1]
        self.service.override["genuine"] = {"genuine": False, "reason": "Contains an answer"}
        with judge.Judge(self.root / "raw.jsonl", max_calls=10) as j:
            row = score.evaluate(
                q,
                answer("q2", status="insufficient", answer="It is blue.", claims=[]),
                None,
                j,
            )
        self.assertFalse(row["correct"])
        self.assertEqual(row["decision_reason"], "gap_answer")
        self.assertEqual(
            decision.decision(self.qs[0], answer(status="insufficient", claims=[]))["decision_reason"],
            "unnecessary_abstention",
        )

    def test_wrong_generator_family_stops_before_requests(self):
        core.write_rows(self.responses, [answer(model_id="google/gemini-3.5-flash")])
        with self.assertRaises(ValueError):
            self.cli_score(self.responses)
        self.assertFalse(self.service.payloads)
        for name in ("unknown", "gemini", "qwen-gemini", "google/other", "gemma", "qwen-gemma"):
            with self.assertRaises(ValueError):
                decision.family(name)

    def test_lock_scope_and_single_reservation(self):
        core.locked_files("dev", self.questions, self.pages)
        self.assertFalse((self.root / "benchmark/test.jsonl").exists())
        plan = self.root / "build/eval-plan.json"
        core.write_rows(self.responses, [answer()])
        core.write(
            plan,
            {
                "protocol_sha256": core.sha(core.PROTOCOL),
                "lock_sha256": core.sha(self.lock),
                "judge_provider": "google",
                "arms": {"a": core.sha(self.responses)},
                "comparisons": {},
            },
        )
        core.reserve_test(plan, "a", "score", self.responses)
        with self.assertRaises(FileExistsError):
            core.reserve_test(plan, "a", "score", self.responses)
        with self.assertRaises(ValueError):
            core.locked_files("dev", self.root / "benchmark/test.jsonl", self.pages)
        self.pages.write_text("changed")
        with self.assertRaises(ValueError):
            core.locked_files("dev", self.questions, self.pages)

    def test_pairing_blind_tie_unverified_and_replay(self):
        other = self.root / "build/right.jsonl"
        for path, enabled in ((self.responses, False), (other, True)):
            core.write_rows(
                path,
                [
                    arm(enabled),
                    arm(enabled, question_id="q2", status="insufficient", claims=[]),
                    arm(enabled, question_id="q3", source_run_id="different" if enabled else None),
                ],
            )
        baseline, candidate = [self.cli_score(path) for path in (self.responses, other)]
        local = self.cli("compare", "--baseline", baseline, "--candidate", candidate)
        self.assertEqual(core.read(local / "summary.json")["correct_delta"]["estimate"], 0)
        pair = self.cli(
            "compare",
            "--baseline",
            baseline,
            "--candidate",
            candidate,
            "--skills",
            "--live",
            "--max-calls",
            "3",
        )
        result = core.read(pair / "summary.json")["skills"]["all"]
        self.assertEqual((result["ties"], result["unverified_pairs"]), (1, 1))
        self.assertEqual(result["coverage"], 0.5)
        self.assertEqual(result["noninferiority"]["result"], "inconclusive")
        request = core.loads(self.service.payloads[-1]["contents"][0]["parts"][0]["text"])
        self.assertEqual(set(request), {"question", "A", "B"})
        self.cli("replay", "--run", pair)

    def test_rejected_request_resume_does_not_repeat_successes(self):
        core.write_rows(
            self.responses, [answer(), answer("q2", status="insufficient", claims=[]), answer("q3")]
        )
        attempted = []

        def upstream(body, key):
            attempted.append(core.digest(body))
            if len(attempted) in (4, 5):
                raise judge.JudgeFailure("http_429")
            return self.service(body, key)

        with patch.object(judge, "request_google", upstream), patch.object(judge.time, "sleep") as pause:
            with self.assertRaises(transport.TransportInterrupted):
                self.cli_score(self.responses)
            (first,) = (self.root / "runs").iterdir()
            self.assertEqual(core.read(first / "manifest.json")["abort"], "TransportInterrupted")
            self.assertEqual(len(list((first / "partials").glob("*.json"))), 2)
            self.assertEqual(len(core.rows(first / "raw.jsonl")), 4)
            self.assertEqual(attempted[-1], attempted[-2])
            self.assertEqual(pause.call_count, 1)
            second = self.cli("resume", "--run", first, "--live")
            self.assertEqual(len(attempted), 6)
            self.assertEqual(core.read(second / "summary.json")["judge_calls"], 6)
            self.assertEqual(core.read(second / "summary.json")["correct_count"], 3)
            self.assertEqual(
                [x["error"] for x in core.rows(second / "raw.jsonl")[3]["attempts"]],
                ["http_429", "http_429", None],
            )
            for i in (0, 1):
                relative = f"partials/{i:08}.json"
                self.assertEqual((first / relative).read_bytes(), (second / relative).read_bytes())
            with self.assertRaises(FileExistsError):
                self.cli("resume", "--run", first, "--live")
            self.cli("replay", "--run", second)
            self.assertEqual(len(attempted), 6)

    def test_router_preserves_schema_parts_and_image_bytes(self):
        data = {"question": "Shape?", "atoms": {"C1": "Blue"}}
        original = judge.payload(
            "Inspect", data, evidence_blind.EVIDENCE_SCHEMA, [("P1", "image/png", self.binary.read_bytes())]
        )
        direct, relayed = core.loads(original), core.loads(transport.openrouter_body(original))
        self.assertEqual(direct["systemInstruction"]["parts"][0]["text"], relayed["messages"][0]["content"])
        self.assertEqual(
            direct["generationConfig"]["responseJsonSchema"],
            relayed["response_format"]["json_schema"]["schema"],
        )
        self.assertEqual(direct["generationConfig"]["seed"], relayed["seed"])
        self.assertFalse(relayed["provider"]["allow_fallbacks"])
        parts = relayed["messages"][1]["content"]
        self.assertEqual(core.loads(parts[0]["text"]), data)
        self.assertEqual(parts[1]["text"], "P1")
        self.assertEqual(
            base64.b64decode(parts[2]["image_url"]["url"].split(",")[1]), self.binary.read_bytes()
        )
        accepted = {
            "model": "google/gemini-3.6-flash",
            "provider": "Google AI Studio",
            "choices": [
                {"message": {"content": '{"ok":true}', "reasoning": "DISCARD"}, "finish_reason": "stop"}
            ],
            "usage": {"discard": "DISCARD"},
        }
        path = self.root / "raw.jsonl"
        with (
            patch.object(transport, "_post", return_value=accepted),
            judge.Judge(path, max_calls=1, provider="openrouter") as j,
        ):
            self.assertEqual(j("check", "test", {}, judge.record(ok=judge.BOOL)), {"ok": True})
        self.assertNotIn("DISCARD", path.read_text())
        self.assertEqual(core.rows(path)[0]["upstream"], "Google AI Studio")
        accepted["provider"] = "Unregistered host"
        with (
            patch.object(transport, "_post", return_value=accepted),
            judge.Judge(self.root / "rejected.jsonl", max_calls=1, provider="openrouter") as j,
            self.assertRaisesRegex(judge.JudgeFailure, "wrong_upstream"),
        ):
            j("check", "test", {}, judge.record(ok=judge.BOOL))

    def test_transport_retries_only_explicit_rejections(self):
        for reason, expected_calls in (
            ("http_500", 2),
            ("http_503", 2),
            ("http_400", 1),
            ("http_408", 1),
            ("network_or_json_error", 1),
        ):
            attempted = []

            def temporary(body, key, attempted=attempted, reason=reason):
                attempted.append(body)
                if len(attempted) == 1:
                    raise judge.JudgeFailure(reason)
                return reply({"ok": True})

            with (
                patch.object(judge.time, "sleep"),
                judge.Judge(self.root / (reason + ".jsonl"), max_calls=3, transport=temporary) as j,
            ):
                try:
                    value = j("check", "test", {}, judge.record(ok=judge.BOOL))
                    self.assertTrue(value["ok"])
                except judge.JudgeFailure as exc:
                    self.assertEqual(str(exc), reason)
                self.assertEqual(j.calls, expected_calls)
                self.assertEqual(len(set(attempted)), 1)

    def test_blocked_review_and_no_identity_in_packet_case(self):
        doc = self.root / "build/clearance.json"
        core.write(doc, {"approved": False})
        doc.chmod(0o600)
        with self.assertRaises(ValueError):
            clinician_form.approval(doc, "R00000000", self.root / "runs/example", "clinical", 1)
        data = self.evaluate(answer())
        images = {}
        case, private = clinician_form.clinical_case(
            self.qs[0], answer(), data, evidence_blind.Pages(self.pages), images, random.Random(1)
        )
        for hidden in ("qwen4", PAGE, "judge", "verdict", "candidate_side", "question_id"):
            self.assertNotIn(hidden, core.canonical(case))
        self.assertEqual(private["pages"]["P1"]["page_id"], PAGE)
        with self.assertRaises(ValueError):
            clinician_form.validate_export(
                {"packet": "x", "ratings": {}}, "x", [{"id": "hidden"}], "clinical"
            )
        hostile = "</script><script>window.unsafe()</script>"
        html = clinician_form.render({"question": hostile})
        self.assertNotIn(hostile, html)
        self.assertIn("connect-src 'none'", html)
        if shutil.which("node"):
            script = html.split("<script>")[-1].split("</script>")[0]
            subprocess.run(["node", "--check"], input=script, text=True, check=True)

    @unittest.skipUnless(shutil.which("node"), "Node unavailable")
    def test_initial_form_render_and_empty_export_refusal(self):
        images = {}
        rng = random.Random(1)
        record = self.evaluate(answer())
        clinical, _ = clinician_form.clinical_case(
            self.qs[0], answer(), record, evidence_blind.Pages(self.pages), images, rng
        )
        pair, _ = clinician_form.paired_case(self.qs[0], answer(), answer(), rng)
        for mode, example in (("clinical", clinical), ("expert", pair)):
            data = {
                "packet": "test",
                "mode": mode,
                "images": images,
                "fields": clinician_form.FIELDS,
                "cases": [dict(example, id="case1"), dict(example, id="case2", question="Second?")],
            }
            subprocess.run(
                ["node", str(Path(__file__).with_name("check_form.cjs"))],
                check=True,
                input=clinician_form.render(data),
                text=True,
                timeout=5,
            )


class StatisticsAndTransport(unittest.TestCase):
    def test_cluster_sampling_does_not_average_family_means(self):
        # A has three rows, B only one. Sample means are exactly 0, 0.75 or 1.
        values = [("a", 1), ("b", 0), ("a", 1), ("a", 1)]
        result = stats.bootstrap(values, replicates=1000)
        self.assertEqual(result["estimate"], 0.75)
        self.assertEqual(result["ci95"], [0, 1])
        self.assertEqual(stats.bootstrap(reversed(values), replicates=1000), result)
        self.assertIsNone(stats.bootstrap([("a", 1)])["ci95"])
        self.assertIsNone(stats.bootstrap([])["estimate"])

    def test_matching_and_noninferiority(self):
        baseline = [item(f"q{i}", f"f{i}", correct=False, judge_errors={}) for i in range(25)]
        candidate = [dict(x, correct=i % 2 == 0) for i, x in enumerate(baseline)]
        ratings = [{"equal_input_protocol": True} for _ in baseline]
        pairs = stats.pair_rows(baseline, candidate[::-1])
        self.assertEqual(stats.paired(pairs, **SMALL)["improved"], 13)
        self.assertEqual(ab_skills.noninferiority(pairs, ratings, **SMALL)["result"], "criterion_met")
        self.assertEqual(
            ab_skills.noninferiority(pairs[:5], ratings[:5], **SMALL)["result"], "inconclusive"
        )
        same = stats.pair_rows(baseline, baseline)
        self.assertEqual(ab_skills.noninferiority(same, ratings, **SMALL)["result"], "inconclusive")
        with self.assertRaises(ValueError):
            stats.pair_rows(baseline, candidate[:-1])
        with self.assertRaises(ValueError):
            stats.pair_rows(baseline, [dict(candidate[0], family_id="wrong"), *candidate[1:]])

    def test_skill_routing(self):
        r = arm(True)
        self.assertEqual(audience.routing("expert", r), "correct")
        self.assertEqual(audience.routing("patient", r), "wrong")
        self.assertEqual(audience.routing("expert", dict(r, skill=None)), "absent")
        self.assertEqual(audience.routing("expert", dict(r, skills_loaded=["a", "b"])), "ambiguous")
        self.assertFalse(ab_skills.fixed_inputs(arm(), dict(r, skill_selection="oracle")))

    def test_revision_and_rate_limits(self):
        (core.ROOT / "runs").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=core.ROOT / "runs", prefix="eval-judge-") as tmp:
            path = Path(tmp) / "raw.jsonl"

            def changed(body, key):
                return reply({"pass": True}, revision="unregistered-model")

            schema = judge.record(**{"pass": judge.BOOL})
            with judge.Judge(path, max_calls=2, transport=changed) as j:
                with self.assertRaisesRegex(judge.JudgeFailure, "revision_mismatch"):
                    j("test", "check", {}, schema)
                with self.assertRaisesRegex(judge.JudgeFailure, "judge_halted"):
                    j("test", "check", {}, schema)
                self.assertEqual(j.calls, 1)
            raw = core.rows(path)
            self.assertEqual(raw[0]["model_version"], "unregistered-model")
            with judge.Judge(
                Path(tmp) / "raw2.jsonl", max_calls=1, transport=lambda *_: reply({"pass": True})
            ) as j:
                j("test", "check", {}, schema)
                with self.assertRaisesRegex(judge.JudgeFailure, "call_limit"):
                    j("test", "check", {}, schema)
            with (
                self.assertRaisesRegex(ValueError, "Mismatched"),
                judge.Judge(Path(tmp) / "replay.jsonl", max_calls=2, replay=path) as j,
            ):
                j("test", "changed", {}, schema)

    def test_schema_refuses_missing_extra_and_coerced_fields(self):
        schema = judge.record(count=judge.INT)
        for candidate in ({}, {"count": True}, {"count": 1, "extra": "x"}, {"count": "1"}):
            with self.assertRaises(judge.JudgeFailure):
                judge.validate(candidate, schema)


if __name__ == "__main__":
    unittest.main()
