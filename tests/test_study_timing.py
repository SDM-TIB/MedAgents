"""Two fictional arms, one derived answer and one downstream comparison."""

import json

import pytest

from eval.core import read, sha, write
from infra import study_timing

check = study_timing.check


def time_at(second):
    return f"2026-01-01T12:00:{second:02d}+00:00"


def save(path, **data):
    path.parent.mkdir(parents=True, exist_ok=True)
    write(path, data)
    return sha(path)


@pytest.fixture()
def trial(tmp_path):
    study = tmp_path / "study/test"
    seals = tmp_path / "seals/lock"
    runs = tmp_path / "runs"
    dev_sha = save(study.parent / "dev/complete.json", phase="dev", completed=time_at(0))
    arms = {"a": {"run_id": "a", "source": None}, "b": {"run_id": "b", "source": "a"}}
    pairs = {"contrast": {"baseline": "a", "candidate": "b"}}
    state = save(
        study / "design.json",
        arms=arms,
        comparisons=pairs,
        phase="test",
        commit="abc",
        locks={"benchmark": "lock"},
        development_sha256=dev_sha,
    )
    plan = save(
        study / "evaluation.json",
        arms={"a": "a", "b": "b"},
        comparisons=pairs,
        lock_sha256="lock",
        design_sha256=state,
    )
    seals.mkdir(parents=True)
    write(seals / "plan.sha256", plan)
    for name, start in [("a", 1), ("b", 3)]:
        save(study / f"generate-{name}.json", run_id=name, started=time_at(start), design_sha256=state)
        save(
            runs / name / "manifest.json",
            run_id=name,
            started=time_at(start),
            finished=time_at(start + 1),
            git={"commit": "abc"},
            state="completed",
            outputs_sha256={"responses.jsonl": name},
        )
    receipts = {}
    for kind, key, start in [("score", "a", 5), ("score", "b", 5), ("compare", "contrast", 10)]:
        task = f"{kind}-{key}"
        save(study / f"{task}.started", created=time_at(start))
        save(seals / f"{task}.json", arm=key, kind=kind, reserved=time_at(start))
        common = {
            "commit": "abc",
            "abort": None,
            "logical_run_id": task,
            "outputs_sha256": {"summary.json": "summary"},
        }
        live = save(
            runs / task / "manifest.json",
            **common,
            run_id=task,
            kind=kind,
            parameters={"arm": key},
            started=time_at(start + 1),
            finished=time_at(start + 2),
        )
        replay = save(
            runs / (task + "-copy") / "manifest.json",
            **common,
            run_id=task + "-copy",
            kind="replay",
            started=time_at(start + 2),
            finished=time_at(start + 3),
        )
        receipts[task] = save(
            study / f"{task}.json",
            run_id=task,
            manifest_sha256=live,
            replay=task + "-copy",
            replay_sha256=replay,
        )
    save(
        study / "complete.json", phase="test", design_sha256=state, receipts=receipts, completed=time_at(14)
    )

    def fetch(path, expected=None):
        assert expected is None or expected == sha(path)
        return read(path)

    return study, seals, runs, fetch


def test_replay_boundaries_and_delayed_reservation(trial):
    result = check(*trial)
    assert result["reservations"] == result["replays"] == 3
    assert result["last_answer"] == time_at(4)
    assert result["first_reservation"] == time_at(5)


@pytest.mark.parametrize(
    "file,field,change",
    [
        ("generate-b.json", "started", time_at(1)),  # before its source was finished
        ("score-a.started", "created", time_at(3)),  # before all answers were ready
        ("compare-contrast.started", "created", time_at(7)),  # before both replays
        ("complete.json", "completed", time_at(12)),
        ("score-a.started", "created", "2026-01-01T12:00:05"),
        ("generate-a.json", "design_sha256", "other"),
    ],
)
def test_reject_out_of_sequence_or_changed_plan(trial, file, field, change):
    path = trial[0] / file
    path.write_text(json.dumps({**read(path), field: change}))
    with pytest.raises(ValueError):
        check(*trial)


def test_extra_reservation(trial):
    save(trial[1] / "score-extra.json", arm="extra")
    with pytest.raises(ValueError, match="Unmatched"):
        check(*trial)
