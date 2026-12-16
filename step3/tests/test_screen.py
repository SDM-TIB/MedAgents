"""Synthetic end-to-end seal and score manifests, with no network or study data."""

import json
from collections import Counter

import pytest
import yaml

from step3.s1_model_selection import screen_dev
from study_support.s1_judge import transport
from study_support.s3_scoring import core


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture
def study(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "ROOT", tmp_path)
    monkeypatch.setattr(transport, "profile", lambda provider: {"provider": provider})
    monkeypatch.setattr(transport, "routes", lambda p: {p["judge_provider"]})
    frozen = tmp_path / "step2/s4_combined_search/FROZEN.yaml"
    frozen.parent.mkdir(parents=True)
    frozen.write_text("{}")
    monkeypatch.setattr(screen_dev.config, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        screen_dev, "_locks", lambda: {"benchmark": "lock", "P3": "p3", "P4": "p4", "P5": "p5"}
    )
    monkeypatch.setattr(screen_dev, "_head", lambda: "commit")
    monkeypatch.setattr(core, "now", lambda: "2026-01-01T00:02:00+00:00")
    monkeypatch.setattr(
        screen_dev.config, "load_model", lambda n: {"_sha256": n, "model_id": n, "harness": n}
    )
    questions = [
        {
            "question_id": f"q{i}",
            "family_id": f"f{i}",
            "audience": "patient" if i % 2 else "expert",
            "answerable": True,
        }
        for i in range(4)
    ]
    dev = tmp_path / "step1/s6_question_set/dev.jsonl"
    jsonl(dev, questions)
    pages = tmp_path / "step1/s1_split_dedup/pages.tsv"
    pages.parent.mkdir(parents=True)
    pages.write_text("page_id\n")
    responses = {}
    for i, name in enumerate(screen_dev.CANDIDATES):
        path = tmp_path / "runs" / name / "responses.jsonl"
        jsonl(path, [{"question_id": q["question_id"], "model": name, "stage": "s3"} for q in questions])
        manifest = {
            "run_id": name,
            "state": "completed",
            "started": "2026-01-01T00:00:00+00:00",
            "finished": "2026-01-01T00:01:00+00:00",
            "git": {"commit": "commit", "dirty_agent_or_protocols": False},
            "stage": "s3",
            "images": True,
            "skills_mode": "off",
            "skills": [],
            "model": {"name": name},
            "model_file": {"sha256": name},
            "benchmark": {"path": str(dev), "sha256": core.sha(dev), "questions": 4},
            "extra": {"argv": []},
            "source_responses": None,
            "outputs_sha256": {"responses.jsonl": core.sha(path)},
            "aborted": [],
            "budget": {"a": 1},
            "budget_sha256": screen_dev.config.canonical_sha256({"a": 1}),
            "seed": 0,
            "corpus": {"sha256": "corpus"},
            "retrieval": {
                "frozen_sha256": core.sha(frozen),
                "command": f"python -m step2 search --query {{query}} --k {{k}} --local-port {9000 + i}",
                "mode": "oneshot",
            },
            "prompts_sha256": "prompt",
        }
        write(path.with_name("manifest.json"), manifest)
        responses[name] = path
    screen = tmp_path / "runs/screen/screen.json"
    args = ["seal", "--output", str(screen)]
    for name, path in responses.items():
        args += ["--response", f"{name}={path}"]
    return tmp_path, questions, responses, screen, args


def score(study, name, strict, errors=(), reasons=None, started="2026-01-01T00:03:00+00:00"):
    root, questions, responses, _, _ = study
    directory = root / "runs" / ("score-" + name)
    rows = []
    for i, q in enumerate(questions):
        row = dict(
            q,
            strict=i < strict,
            judge_errors={"content": "transport"} if i in errors else {},
            decision_reason=(reasons or {}).get(i, "correct"),
        )
        rows.append(row)
    jsonl(directory / "scores.jsonl", rows)
    jsonl(directory / "response_audit.jsonl", [])
    counts = {k: sum(r["decision_reason"] == k for r in rows) for k in screen_dev.TECHNICAL_FAILURES}
    je = dict(Counter(f"{a}/{b}" for r in rows for a, b in r["judge_errors"].items()))
    summary = {
        "generator": name,
        "n": 4,
        "strict": {"estimate": strict / 4, "ci95": [0, 1]},
        "strict_count": strict,
        "error_counts": counts,
        "judge_errors": je,
        "judge_error_questions": sum(bool(r["judge_errors"]) for r in rows),
        "response_audit_entries": 0,
        "complete_judgments": not je,
    }
    write(directory / "summary.json", summary)
    response = responses[name]
    params = {
        "split": "dev",
        "questions": "step1/s6_question_set/dev.jsonl",
        "pages": "step1/s1_split_dedup/pages.tsv",
        "responses": str(response.relative_to(root)),
        "judge": core.CONFIG,
        "provider": "provider",
        "judge_provider": "provider",
        "judge_fallback": None,
        "route": {"provider": "provider"},
        "max_calls": 100,
    }
    inputs = {
        str(p.relative_to(root)): core.sha(p)
        for p in (
            response,
            response.with_name("manifest.json"),
            root / "step1/s6_question_set/dev.jsonl",
            root / "step1/s1_split_dedup/pages.tsv",
        )
    }
    outputs = {p.name: core.sha(p) for p in directory.iterdir()}
    manifest = {
        "run_id": directory.name,
        "kind": "score",
        "abort": None,
        "started": started,
        "finished": "2026-01-01T00:04:00+00:00",
        "commit": "commit",
        "parameters": params,
        "inputs_sha256": inputs,
        "outputs_sha256": outputs,
    }
    write(directory / "manifest.json", manifest)
    return directory


def select_args(study, scores):
    root, _, _, screen, _ = study
    args = ["select", "--screen", str(screen), "--output", str(root / "SELECTED.yaml")]
    for name, path in scores.items():
        args += ["--score", f"{name}={path}"]
    return args


def test_selects_and_reports_sensitivity(study):
    root, _, _, _, args = study
    assert screen_dev.main(args) == 0
    scores = {
        "qwen4": score(study, "qwen4", 3),
        "inkling2": score(study, "inkling2", 2, errors=(3,)),
        "lfm3": score(study, "lfm3", 1),
    }
    assert screen_dev.main(select_args(study, scores)) == 0
    result = yaml.safe_load((root / "SELECTED.yaml").read_text())
    assert result["selected"] == "qwen4"
    assert result["ranking_invariant"] is True  # equality at upper bound uses fixed order
    assert result["candidates"]["inkling2"]["upper_bound"] == 0.75
    assert result["candidates"]["inkling2"]["audience"]["patient"]["judge_error_questions"] == 1
    with pytest.raises(ValueError, match="fixed once"):
        screen_dev.main(select_args(study, scores))


def test_tie_break_and_non_invariant(study):
    root, _, _, _, args = study
    screen_dev.main(args)
    scores = {
        "qwen4": score(study, "qwen4", 2, reasons={3: "format"}),
        "inkling2": score(study, "inkling2", 2),
        "lfm3": score(study, "lfm3", 1, errors=(1, 2, 3)),
    }
    screen_dev.main(select_args(study, scores))
    result = yaml.safe_load((root / "SELECTED.yaml").read_text())
    assert result["selected"] == "inkling2" and result["decided_by_tie_break"]
    assert not result["ranking_invariant"]


def test_one_seal_per_lock(study):
    _, _, _, _, args = study
    screen_dev.main(args)
    args[-1] = args[-1]  # same binding, a second output still cannot reserve the lock
    args[args.index("--output") + 1] = str(study[0] / "another/screen.json")
    with pytest.raises(FileExistsError):
        screen_dev.main(args)


@pytest.mark.parametrize("bad", ["time", "commit", "split", "hash", "ids", "audit"])
def test_rejects_bad_scores(study, bad):
    root, _, _, _, args = study
    screen_dev.main(args)
    scores = {n: score(study, n, 2) for n in screen_dev.CANDIDATES}
    folder = scores["qwen4"]
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if bad == "time":
        manifest["started"] = "2026-01-01T00:02:00+00:00"
    elif bad == "commit":
        manifest["commit"] = "other"
    elif bad == "split":
        manifest["parameters"]["split"] = "test"
    elif bad == "hash":
        manifest["inputs_sha256"][manifest["parameters"]["responses"]] = "wrong"
    elif bad == "ids":
        rows = core.rows(folder / "scores.jsonl")
        rows[0]["question_id"] = "other"
        jsonl(folder / "scores.jsonl", rows)
        manifest["outputs_sha256"]["scores.jsonl"] = core.sha(folder / "scores.jsonl")
    else:
        jsonl(folder / "response_audit.jsonl", [{"error": "duplicate"}])
        manifest["outputs_sha256"]["response_audit.jsonl"] = core.sha(folder / "response_audit.jsonl")
    write(manifest_path, manifest)
    with pytest.raises(ValueError):
        screen_dev.main(select_args(study, scores))
    assert not (root / "SELECTED.yaml").exists()


def test_run_refuses_test(tmp_path):
    with pytest.raises(SystemExit, match="development split only"):
        screen_dev.main(["run", "--benchmark", str(tmp_path / "test.jsonl")])
