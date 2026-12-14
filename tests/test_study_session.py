"""Synthetic interruption and preflight checks. No process or network access."""

import pytest

from eval.core import read, sha, write
from infra import record
from infra import study_session as session

SESSION = "20261214T010000Z-study-session-1234567890"
INNER = "20261214T010001Z-generation-screen-1234567891"
LABEL = "cc-lfm3-123456abcdef"


@pytest.fixture
def job(tmp_path, monkeypatch):
    monkeypatch.setattr(session, "ROOT", tmp_path)
    monkeypatch.setattr(record, "ROOT", tmp_path)
    monkeypatch.setattr(record, "git", lambda *_: "abc")

    def blocked(*args, **kwargs):
        pytest.fail("No network, GPU or model calls")

    for field in ("api", "instances", "release"):
        monkeypatch.setattr(session.vast, field, blocked)
    monkeypatch.setattr(session.client, "search", blocked)
    monkeypatch.setattr(session.study_run, "generate", blocked)
    monkeypatch.setattr(session, "live", blocked)
    monkeypatch.setattr(
        session, "verified", lambda _: {"commit": "abc", "arms": {"lfm3": {"model": "lfm3", "stage": "s3"}}}
    )
    parent = tmp_path / "runs" / SESSION
    inner = tmp_path / "runs" / INNER
    parent.mkdir(parents=True, mode=0o700)
    inner.mkdir(mode=0o700)
    lease = inner / "lfm"
    lease.mkdir(mode=0o700)
    args = {
        "phase": "screen",
        "arms": ["lfm3"],
        "jobs_per_arm": 4,
        "uses_lfm": True,
        "probe_budget_seconds": 45,
        "lfm_seconds": 18000,
    }
    for path in (parent, inner):
        write(path / "start.json", {"run_id": path.name, "commit": "abc", "parameters": args})
    return parent, inner, lease


def bind(job, *, rented=True):
    parent, inner, lease = job
    write(parent / "generation.json", {"id": inner.name, "start_sha256": sha(inner / "start.json")})
    write(lease / "intent.json", {"label": LABEL, "machine": 3})
    if rented:
        write(lease / "rented.json", {"label": LABEL, "instance_id": 25})


def test_release_only_the_attached_unconfirmed_worker(job, monkeypatch):
    parent, _, lease = job
    calls = []
    monkeypatch.setattr(session.vast, "release", lambda *a: calls.append(a))
    session.check_leases(parent)
    assert not calls
    bind(job)
    session.check_leases(parent)
    assert calls == [(parent, LABEL, 25)] and not (lease / "released.json").exists()


def test_verified_release_writes_only_outer_acknowledgment(job):
    parent, _, lease = job
    bind(job)
    write(lease / "released.json", {"verified": True, "instance_id": 25})
    session.check_leases(parent)
    assert read(parent / "generator-release.json") == read(lease / "released.json")


def test_recover_early_start_by_label_and_host(job, monkeypatch):
    parent, _, _ = job
    bind(job, rented=False)
    calls = []
    monkeypatch.setattr(session.vast, "release", lambda *a: calls.append(a))
    active = [{"label": LABEL, "machine_id": 5, "id": 27}]
    monkeypatch.setattr(session.vast, "instances", lambda: active)
    with pytest.raises(ValueError, match="host"):
        session.check_leases(parent)
    assert not calls
    active[0]["machine_id"] = 3
    session.check_leases(parent)
    assert calls == [(parent, LABEL, 27)]


def test_wrong_label_and_modified_proof_stop_cleanup(job):
    parent, inner, lease = job
    bind(job, rented=False)
    write(lease / "rented.json", {"label": LABEL + "other", "instance_id": 25})
    with pytest.raises(ValueError, match="mismatch"):
        session.check_leases(parent)
    (inner / "start.json").write_text("{}")
    with pytest.raises(ValueError, match="receipt changed"):
        session.check_leases(parent)


def test_too_slow_probe_precedes_reservation(job, monkeypatch):
    parent, _, _ = job
    calls = []
    monkeypatch.setattr(session.client, "search", lambda q, **kw: calls.append(q))
    stamps = iter((0.0, 2.0, 3.0, 15.0))
    monkeypatch.setattr(session.time, "monotonic", lambda: next(stamps))
    with pytest.raises(ValueError, match="before arm reservation"):
        session.worker(parent.name)
    assert calls == list(session.PROBES)
    assert read(parent / "preflight.json")["estimated_serial_burst_seconds"] == 48
    assert not (parent / "generation.json").exists()


def test_worker_binds_generation_before_lease_and_cannot_restart(job, monkeypatch):
    parent, inner, _ = job
    monkeypatch.setattr(session.client, "search", lambda *a, **kw: [])

    def generate(phase, keys, jobs, seconds, *, on_start):
        assert (phase, keys, jobs, seconds) == ("screen", ["lfm3"], 4, 18000)
        on_start(inner)

    monkeypatch.setattr(session.study_run, "generate", generate)
    session.worker(parent.name)
    assert read(parent / "generation.json")["id"] == inner.name
    with pytest.raises(FileExistsError):
        session.worker(parent.name)
    write(parent / "manifest.json", {"abort": None})
    with pytest.raises(ValueError, match="ended"):
        session.worker(parent.name)


def test_parent_checks_lease_even_on_search_failure(job, tmp_path, monkeypatch):
    monkeypatch.setattr(session.study_run, "validate_batch", lambda *_: None)
    monkeypatch.setattr(session.study_run, "PYTHON", job[0] / "start.json")
    monkeypatch.setattr(session, "location", lambda _: tmp_path)
    write(tmp_path / "design.json", {})
    (tmp_path / "retrieval").mkdir()
    write(tmp_path / "retrieval/FROZEN.yaml", {})
    calls = []
    monkeypatch.setattr(session, "check_leases", lambda parent: calls.append(parent))

    def live(args, **kw):
        assert args[1:4] == ["-m", "infra.study_session", "worker"]
        raise TimeoutError("interrupted")

    monkeypatch.setattr(session, "live", live)
    with pytest.raises(TimeoutError):
        session.start("screen", ["lfm3"], 4, 21600, 18000, 45, [])
    assert len(calls) == 1 and read(calls[0] / "manifest.json")["abort"] == "TimeoutError"
