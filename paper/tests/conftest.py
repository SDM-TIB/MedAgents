"""A synthetic repository under a temporary root. No benchmark, guideline or model output.

Runs are written with the real run writers of `eval` and `retrieval`, and their aggregates with
the real statistics, so the fixtures have the shape of genuine artifacts. Every outcome is an
invented pattern. None of it is a measurement.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from eval import ab_skills, core, score, stats
from eval.transport import profile, registration
from retrieval import metrics, pipeline, records
from retrieval.channels.fusion import Hit
from retrieval.corpus import Gold
from retrieval.tests.conftest import synthetic_revision

COMMIT = "c" * 40
PROVIDER = "google"
FAMILIES = [f"fam{i}" for i in range(6)]
# One invented outcome per question, cycled with an offset per arm.
OUTCOMES = ("strict", "strict", "wrong_content", "unsupported", "abstained", "abort", "strict")
PLAN = "build/eval-test-plan.json"


def _hex(*parts) -> str:
    return core.digest(json.dumps(parts).encode())


def _region(qid: str) -> dict:
    page = f"doc-{qid}_p0001"
    return {
        "page_id": page, "doc_id": f"doc-{qid}", "image_sha256": _hex("image", qid),
        "source_sha256": _hex("source", qid), "page_num": 1, "printed_page": "12", "box": [10, 20, 300, 400],
        "box_1000": [5, 10, 150, 200], "detail": "synthetic region text that must never be exported",
    }  # fmt: skip


def _row(qid, family, audience, answerable, outcome, model) -> dict:
    """One per-question score row, as `eval.score.evaluate` would shape it."""
    answered = outcome in ("strict", "wrong_content", "unsupported")
    if not answerable:
        answered = outcome == "wrong_content"  # an invented answer to a gap question
        status = "answered" if answered else "error" if outcome == "abort" else "insufficient"
        reason = "gap_answer" if answered else "abort" if outcome == "abort" else "correct"
    else:
        status = "answered" if answered else "error" if outcome == "abort" else "insufficient"
        reason = "correct" if answered else "abort" if outcome == "abort" else "unnecessary_abstention"
    row = {
        "question_id": qid, "family_id": family, "audience": audience, "answerable": answerable,
        "model": model, "status": status, "decision": reason == "correct", "decision_reason": reason,
        "content_pass": None, "audience_pass": None, "content_result": None,
        "audience_result": None, "skill_correct": None, "judge_errors": {},
        "judge_group": PROVIDER if answered else "no_judge", "elapsed_seconds": 1.0 + len(qid) / 10,
        "correct": reason == "correct" and not answerable,
    }  # fmt: skip
    if answered:
        row.update(
            audience_result={"pass": True}, audience_pass=True,
        )  # fmt: skip
        if answerable:
            met = outcome != "wrong_content"
            row.update(
                content_result={"criteria": [{"id": "K1", "verdict": "met" if met else "wrong", "reason": "x"}],
                                "pass": met, "reason": "x"},
                content_pass=met, correct=met,
            )  # fmt: skip
    return row


def score_rows(offset: int, model: str) -> list[dict]:
    rows = []
    for f, family in enumerate(FAMILIES):
        for q, (audience, answerable) in enumerate(
            (("expert", True), ("patient", True), ("expert", False))
        ):
            outcome = OUTCOMES[(3 * f + q + offset) % len(OUTCOMES)]
            rows.append(_row(f"q-{family}-{q}", family, audience, answerable, outcome, model))
    return rows


class World:
    """Factory for synthetic runs below one temporary repository root."""

    def __init__(self, root: Path):
        self.root = root
        for name in (
            "benchmark/LOCK.sha256",
            "benchmark/dev.jsonl",
            "benchmark/test.jsonl",
            "corpus/pages.tsv",
        ):
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"synthetic {name}\n")
        (root / "runs").mkdir()
        (root / "build").mkdir()

    # -- P5 ------------------------------------------------------------------------------------

    def generation(self, name: str, *, stage="s3", skills="off", state="completed", frozen=None) -> Path:
        """An answering run: only its manifest facts and the digest of its responses matter."""
        folder = self.root / "runs" / name
        folder.mkdir()
        (folder / "responses.jsonl").write_text(f'{{"synthetic":"{name}"}}\n')
        manifest = {
            "run_id": name, "state": state, "stage": stage, "images": True, "skills_mode": skills, "seed": 7,
            "git": COMMIT, "runtime_seconds": 12.5, "prompt": "must never be exported",
            "model": {"name": "qwen4", "model_id": "qwen/qwen4-35b-a3b", "model_revision": "r1", "harness": "qwen-agent"},
            "retrieval": {"frozen_sha256": frozen} if frozen else None,
        }  # fmt: skip
        (folder / "manifest.json").write_text(json.dumps(manifest))
        return folder / "responses.jsonl"

    def plan(self, arms: dict[str, Path], comparisons: dict[str, dict]) -> None:
        plan = {
            "lock_sha256": core.sha(self.root / "benchmark/LOCK.sha256"),
            "protocol_sha256": core.sha(core.PROTOCOL),
            "judge_provider": PROVIDER,
            "arms": {arm: core.sha(responses) for arm, responses in arms.items()},
            "comparisons": comparisons,
        }
        (self.root / PLAN).write_text(json.dumps(plan))

    def score(
        self, responses: Path, *, split="dev", arm=None, offset=0, edit=None, judge_errors=False
    ) -> str:
        """A completed score run. `edit` may alter the rows before they are sealed."""
        relative = lambda path: str(path.relative_to(self.root))
        params = {
            "split": split, "arm": arm, "max_calls": 100, "questions": f"benchmark/{split}.jsonl",
            "responses": relative(responses), "pages": "corpus/pages.tsv", "judge": core.CONFIG,
            "provider": PROVIDER, "route": profile(PROVIDER), "workers": 1, **registration(PROVIDER),
            "plan": PLAN if split == "test" else None,
        }  # fmt: skip
        inputs = [
            self.root / name for name in ("benchmark/LOCK.sha256", params["questions"], "corpus/pages.tsv")
        ]
        inputs += [responses, responses.with_name("manifest.json")]
        if split == "test":
            inputs.append(self.root / PLAN)
        rows = score_rows(offset, "qwen4")
        if judge_errors:
            rows[0]["judge_errors"] = {"content": "timeout"}
            rows[0].update(content_result=None, content_pass=None, correct=False)
        if edit:
            edit(rows)
        with core.run("score", inputs, params) as folder:
            score.save_scores(folder, rows)
            core.write_rows(folder / "raw.jsonl", [{
                "attempts": [{"requested_model": "gemini-3.6-flash", "provider": PROVIDER}],
                "model_version": "gemini-3.6-flash", "upstream": None,
            }])  # fmt: skip
            summary = stats.summarize(rows)
            summary.update(
                generator="qwen4",
                generator_metadata={"model_family": [], "model_id": ["qwen/qwen4-35b-a3b"], "model_revision": ["r1"],
                                    "model_reported": [], "harness": ["qwen-agent"]},
                route_sensitivity=stats.route_sensitivity(rows, PROVIDER),
                response_audit_entries=0, human_calibration="pending",
                complete_judgments=not summary["judge_errors"],
            )  # fmt: skip
            core.write(folder / "summary.json", summary)
        return folder.name

    def compare(self, baseline: str, candidate: str, *, split="dev", arm=None, skills=False) -> str:
        folders = [self.root / "runs" / name for name in (baseline, candidate)]
        params = {
            "baseline": baseline, "candidate": candidate, "skills": skills, "arm": arm, "max_calls": None,
            "provider": PROVIDER, "route": profile(PROVIDER), "workers": 1, **registration(PROVIDER),
            "plan": PLAN if split == "test" else None, "split": split,
        }  # fmt: skip
        inputs = [f / name for f in folders for name in ("manifest.json", "scores.jsonl", "summary.json")]
        with core.run("compare", inputs, params) as folder:
            pairs = stats.pair_rows(*(core.rows(f / "scores.jsonl") for f in folders))
            summary = stats.comparison(pairs)
            summary.update(complete_judgments=True, human_calibration="pending")
            core.write_rows(folder / "deltas.jsonl", [
                {**{k: x[k] for k in ("question_id", "family_id", "audience", "answerable")},
                 "baseline": x["correct"], "candidate": y["correct"], "delta": int(y["correct"]) - int(x["correct"])}
                for x, y in pairs
            ])  # fmt: skip
            core.write_rows(folder / "raw.jsonl", [])
            if skills:
                ratings = [
                    {**{k: x[k] for k in ("question_id", "family_id", "audience", "answerable")},
                     "equal_input_protocol": True, "preference": (0.0, 0.5, 1.0)[i % 3] if x["answerable"] else None,
                     "reason": None if x["answerable"] else "gap", "skill_correct": i % 4 != 0, "routing": "correct"}
                    for i, (x, _) in enumerate(pairs)
                ]  # fmt: skip
                core.write_rows(folder / "preferences.jsonl", ratings)
                summary["skills"] = ab_skills.skill_summary(pairs, ratings, complete=True)
            core.write(folder / "summary.json", summary)
        return folder.name

    # -- P2 ------------------------------------------------------------------------------------

    def freeze(self, *, save_rankings=False) -> dict:
        """Publish a frozen search from invented rankings, computed by the real P2 decision code."""
        images = [_hex("p2-image", i) for i in range(12)]
        gold = {}
        for i in range(12):
            target = frozenset({images[i % 12]})
            figure = target if i % 3 == 0 else frozenset()
            gold[f"dev-{i}"] = Gold(
                FAMILIES[i % len(FAMILIES)], target, target - figure, figure, i % 2 == 0
            )
        rankings = {}
        for method in metrics.SINGLES:
            rankings[method] = {}
            for qid in gold:
                order = images[:]
                random.Random(_hex(method, qid)).shuffle(order)
                rankings[method][qid] = [
                    Hit(f"page-{sha[:8]}", sha, 1.0 / (rank + 1)) for rank, sha in enumerate(order)
                ]
        emitted = []
        decision, aggregates, paired = metrics.evaluate_rankings(rankings, gold, emitted.append)
        table = pipeline._report(aggregates, set(), {})  # the exact published column layout
        frozen = {
            "schema": "cardiocite-p2-freeze-v1", "phase": "dev", "run_id": "search-evaluate-synthetic",
            "freeze_run": "search-freeze-synthetic", "evaluation_manifest_sha256": _hex("evaluation"),
            "inputs_sha256": {"files": {"benchmark/LOCK.sha256": core.sha(self.root / "benchmark/LOCK.sha256")}},
            "dev_results_sha256": core.digest(table.encode()), "paired_sha256": _hex("paired"),
            "selected": decision["selected"], "channels": decision["channels"],
        }  # fmt: skip
        if save_rankings:
            with records.run(self.root, "evaluate", {}, {}) as folder:
                records.write_rows(folder / "responses.jsonl", emitted)
                (folder / "scores.tsv").write_text(table, encoding="utf-8")
                (folder / "paired.tsv").write_text(metrics.tsv(paired), encoding="utf-8")
            frozen.update(
                run_id=folder.name,
                evaluation_manifest_sha256=core.sha(folder / "manifest.json"),
                paired_sha256=core.sha(folder / "paired.tsv"),
            )
        frozen["integrity_sha256"] = records.stamp(frozen)
        (self.root / "retrieval").mkdir()
        (self.root / "retrieval/dev_results.tsv").write_text(table, encoding="utf-8")
        records.write(self.root / "retrieval/FROZEN.yaml", frozen)
        return frozen

    def figure_text(
        self, frozen: dict, *, bound=True, methods=("bm25_figure_ocr", "bm25_figure_text")
    ) -> str:
        """The separately reported add-on run, compared with the frozen search."""
        selected = frozen["selected"]
        rows = [
            {"method": method, "stratum": "figure", "reference": selected, "n": 4, "families": 4,
             "recall_1": 0.25, "recall_3": 0.5, "recall_10": 0.75, "mrr": 0.4, "complete_10": 0.75,
             "delta_10": 0.25 if method != selected else 0.0, "ci_low": -0.25, "ci_high": 0.5}
            for method in (selected, *methods)
        ]  # fmt: skip
        hashes = {"frozen": records.digest(self.root / "retrieval/FROZEN.yaml") if bound else _hex("other")}
        with records.run(self.root, "figure-text", {"k": 10}, hashes) as folder:
            (folder / "scores.tsv").write_text(metrics.tsv(rows), encoding="utf-8")
        return folder.name

    # -- spec ----------------------------------------------------------------------------------

    def spec(self, content: dict) -> Path:
        path = self.root / "build" / f"spec-{_hex(content)[:8]}.json"
        path.write_text(json.dumps({"schema": "cardiocite-paper-spec-v1", **content}))
        return path


@pytest.fixture
def world(tmp_path, monkeypatch) -> World:
    synthetic_revision(monkeypatch, COMMIT)
    monkeypatch.setattr(core, "ROOT", tmp_path)
    monkeypatch.setattr(core, "git", lambda *args: COMMIT if args[0] == "rev-parse" else "")
    return World(tmp_path)


def entry(identifier: str, run: str, label: str | None = None) -> dict:
    return {"id": identifier, "label": label or identifier.replace("_", " "), "run": run}
