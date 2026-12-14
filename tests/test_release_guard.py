"""Public-release checks use fabricated inputs, including both sides of the Git index."""

import json
import subprocess
from types import SimpleNamespace

import pytest

from infra import release_guard as guard


def put(root, name, data):
    item = root / name
    item.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(data, bytes):
        data = (json.dumps(data, sort_keys=True) + "\n").encode()
    item.write_bytes(data)
    return guard.sha(data)


def seal(root, name, paths, extra=None):
    records = {p: guard.sha((root / p).read_bytes()) for p in paths}
    records.update(extra or {})
    return put(root, name, "".join(f"{h}  {p}\n" for p, h in sorted(records.items())).encode())


def manifest(root):
    paths = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    return seal(root, guard.MANIFEST, paths - {guard.MANIFEST})


def check(root, scope="corpus", protected=()):
    return guard.inspect(root, guard.directory_files(root), scope, set(protected))


@pytest.fixture
def corpus(tmp_path):
    put(tmp_path, "README.md", b"Rebuild instructions\n")
    put(tmp_path, "corpus/pipeline/stage.py", b"def stage(): pass\n")
    manifest(tmp_path)
    return tmp_path


def test_corpus_exact_coverage(corpus):
    assert not check(corpus)["blocked"] and not check(corpus)["pending"]
    put(corpus, "requirements.txt", b"example\n")
    assert "invalid-lock manifest.sha256" in check(corpus)["blocked"]
    manifest(corpus)
    put(corpus, "README.md", b"changed instructions\n")
    assert "invalid-lock manifest.sha256" in check(corpus)["blocked"]
    manifest(corpus)
    put(corpus, "protocols/P1-compare.md", b"pilot")
    assert "outside-corpus-scope" in check(corpus)["blocked"]


def test_corpus_cli_needs_manifest_and_no_study_locks(corpus, capsys):
    args = ["--candidate", str(corpus), "--scope", "corpus"]
    assert guard.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["passed"] and result["scope"] == "corpus"
    (corpus / guard.MANIFEST).rename(corpus / "requirements.txt")
    assert guard.main(args) == 1
    assert json.loads(capsys.readouterr().out)["snapshots"]["candidate"]["pending"] == [guard.MANIFEST]


@pytest.mark.parametrize(
    "filename", ["../outside.py", "/outside.py", "a//b.py", "C:\\bad.txt", "a/../b.txt"]
)
def test_unsafe_manifest_reference(filename):
    with pytest.raises(ValueError):
        guard.hashes(("a" * 64 + "  " + filename).encode())


def test_duplicate_and_empty_locks_rejected():
    digest = "f" * 64
    for data in ("", "broken", "0" * 64 + "  README.md", f"{digest}  x\n{digest} *./x\n"):
        with pytest.raises(ValueError):
            guard.hashes(data.encode())


@pytest.mark.parametrize(
    ("payload", "reason"),
    [
        (b"\x00embedded", "unexpected-binary"),
        (b"\x01\x02\x03", "unexpected-binary"),
        (b"\xff\xfe", "unexpected-binary"),
        (b"%PDF-" + b"1.4", "embedded-file"),
        (b"data:image/png;base64," + b"YQ" * 30, "embedded-file"),
        (b"X" * 400, "embedded-file"),
        (b"<" + b"svg viewBox='0 0 1 1'>", "embedded-file"),
        (b'{"raw_output": "private text"}', "private-trace"),
        (b'{"innocent":1}\n{"tool_result":"sensitive"}\n', "private-trace"),
        (b'{"question":"x","criteria":[],"answerable":false,"evidence":[]}', "private-trace"),
        (b'{"seq":2,"run_id":"x","question_id":"y","type":"prompt"}', "private-trace"),
        (b"X_API_KEY=" + b"ABC" * 12, "credential-pattern"),
        (b"Authorization: Bearer " + b"ABC" * 12, "credential-pattern"),
        (b"-----BEGIN " + b"PRIVATE KEY-----", "credential-pattern"),
        (b"https://" + b"user:pass" + b"@example.invalid", "credential-pattern"),
        (b"See /" + b"home/private_user/work", "private-path"),
        (b"See C:" + b"\\Users\\private_user\\work", "private-path"),
    ],
)
def test_disguised_content(corpus, payload, reason):
    put(corpus, "README.md", payload)
    manifest(corpus)
    assert reason in check(corpus)["blocked"]


def test_source_fingerprint_renamed_and_embedded(corpus):
    page = b"This is synthetic\npage text.\n"
    image = b"\x89PNG\r\n\x1a\nSynthetic"
    for payload in (
        page,
        page.replace(b"\n", b"\r\n"),
        {"value": page.decode()},
        b"note\n\n" + page + b"\nnext",
        b'lit = """' + page + b'"""',
        b"\x60\x60\x60\n" + page + b"\x60\x60\x60\n",
        image,
    ):
        put(corpus, "README.md", payload)
        manifest(corpus)
        assert (
            "protected-fingerprint"
            in check(corpus, protected={guard.sha(page), guard.sha(image)})["blocked"]
        )


def test_symlinks_and_hidden_files_are_never_followed(corpus, monkeypatch):
    (corpus / "LICENSE").symlink_to(corpus / "README.md")
    (corpus / ".env").symlink_to(corpus / "README.md")
    (corpus / "build").symlink_to(corpus, target_is_directory=True)
    original = guard.regular_file

    def checked(root, path):
        assert path not in {".env", "build"}
        return original(root, path)

    monkeypatch.setattr(guard, "regular_file", checked)
    findings = check(corpus)["blocked"]
    assert findings["private-path"] == 2
    assert findings["unreadable-or-linked-file"] == 1


def test_index_and_tracked_files_are_distinct(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(guard, "ROOT", tmp_path)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    marker = b"sk-" + b"synthetic" * 4
    put(tmp_path, ".gitignore", b"*.pdf\n")
    put(tmp_path, "forced.pdf", b"ignored")
    put(tmp_path, "README.md", marker)
    put(tmp_path, "notes.txt", b"clean\n")
    subprocess.run(["git", "-C", str(tmp_path), "add", "-f", "."], check=True)
    put(tmp_path, "README.md", b"clean\n")
    put(tmp_path, "notes.txt", b"\x00")
    assert guard.main(["--inspect"]) != 0
    output = capsys.readouterr().out
    assert marker.decode() not in output and str(tmp_path) not in output
    snapshots = json.loads(output)["snapshots"]
    assert snapshots["index"]["blocked"]["credential-pattern"] == 1
    assert "credential-pattern" not in snapshots["tracked"]["blocked"]
    assert snapshots["tracked"]["blocked"]["unexpected-binary"] == 1
    assert all(r["blocked"]["unexpected-file-type"] == 1 for r in snapshots.values())


@pytest.fixture
def full(tmp_path, monkeypatch):
    root = tmp_path
    inventory = put(root, guard.INVENTORY, b"synthetic public inventory\n")
    monkeypatch.setattr(guard.sources, "REGISTRY_SHA256", inventory)
    monkeypatch.setattr(
        guard.sources, "registry", lambda: {"empty": SimpleNamespace(size=0, sha=guard.sha(b""))}
    )
    for name in guard.CATALOG:
        put(root, name, name.encode())
    for name in guard.MODELS:
        family = {"astra": "openai-gpt", "inkling2": "inkling", "lfm3": "liquid", "qwen4": "qwen"}[name]
        put(
            root,
            f"agent/models/{name}.yaml",
            {"name": name, "model_id": name, "model_family": family, "harness": "test"},
        )
    put(
        root,
        "eval/judge.yaml",
        dict.fromkeys(
            ("family", "requested_model", "expected_model_version", "openrouter_model"), "gemini"
        ),
    )
    put(root, "eval/gemma.json", dict.fromkeys(("hf_repo", "relay_model", "served_model_name"), "gemma"))
    paths = {
        1: guard.CATALOG,
        2: {"retrieval/core.py"},
        3: guard.MODEL_FILES
        | {
            "agent/harness/budget.yaml",
            "agent/harness/prompts.py",
            "protocols/P3-selection.md",
            "agent/screen_dev.py",
            "agent/models/screen_dev.py",
        },
        4: {
            "agent/.agents/skills/writing-for-experts/SKILL.md",
            "agent/.agents/skills/writing-for-patients/SKILL.md",
            "agent/.agents/skills/audience_adapter.py",
            "agent/stages/render.py",
        },
        5: guard.JUDGES,
    }
    for n, names in paths.items():
        required = names | {f"protocols/P{n}.md"}
        for path in required:
            if not (root / path).exists():
                put(root, path, path.encode())
        seal(root, f"protocols/P{n}.sha256", required)
    for path in guard.BENCHMARK:
        if path.endswith(".jsonl"):
            put(
                root,
                path,
                {"question": path, "criteria": ["ok"], "answerable": True, "evidence": []},
            )
        else:
            put(root, path, path.encode() + b"\n")
    seal(root, guard.LOCK, guard.BENCHMARK | guard.CATALOG | {"protocols/P1.md", "protocols/P1.sha256"})
    public = guard.CATALOG | {guard.LOCK, "protocols/P2.md", "protocols/P2.sha256"}
    pin = {p: guard.sha((root / p).read_bytes()) for p in public}
    pin["benchmark/dev.jsonl"] = guard.sha((root / "benchmark/dev.jsonl").read_bytes())
    pin["build/corpus/corpus.sqlite"] = "1" * 64
    decision = {
        "schema": "cardiocite-p2-freeze-v1",
        "phase": "dev",
        "selected": "bm25",
        "parameters": {"epsilon": 1e-8},
        "dev_results_sha256": put(root, "retrieval/dev_results.tsv", b"scores"),
        "paired_sha256": "2" * 64,
        "index_sha256": "3" * 64,
        "evaluation_manifest_sha256": "4" * 64,
        "inputs_sha256": {"files": pin, "code": {"retrieval/core.py": guard.sha(b"retrieval/core.py")}},
    }
    decision["integrity_sha256"] = guard.sha(
        json.dumps(decision, sort_keys=True, separators=(",", ":")).encode()
    )
    put(root, guard.FROZEN, decision)
    put(
        root,
        guard.SELECTED,
        {
            "split": "dev",
            "stage": "s3",
            "selected": "qwen4",
            "model_id": "qwen4",
            "harness": "test",
            "model_file_sha256": guard.sha((root / "agent/models/qwen4.yaml").read_bytes()),
            "screen_sha256": "5" * 64,
        },
    )
    return root


def test_stray_benchmark_records_outside_locked_splits_are_blocked(full):
    put(
        full,
        "renamed.md",
        {"question": "x", "criteria": [], "answerable": False, "evidence": []},
    )
    assert "private-trace" in check(full, "full")["blocked"]


def test_public_locks_verify_benchmark_files_and_detect_drift(full, capsys):
    args = ["--candidate", str(full)]
    assert guard.main(args) == 0
    assert json.loads(capsys.readouterr().out)["passed"]
    put(
        full,
        "benchmark/test.jsonl",
        b'{"question":"tampered","criteria":[],"answerable":false,"evidence":[]}\n',
    )
    assert guard.main(args) == 1
    assert "invalid-lock benchmark/LOCK.sha256" in capsys.readouterr().out


def test_inspection_is_explicit_and_never_approves(full, capsys):
    (full / guard.SELECTED).rename(full / "selection-copy.txt")
    args = ["--candidate", str(full)]
    assert guard.main(args) == 1
    capsys.readouterr()
    assert guard.main([*args, "--inspect"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert not result["passed"] and result["snapshots"]["candidate"]["pending"] == [guard.SELECTED]


@pytest.mark.parametrize(
    ("path", "reason"),
    [
        ("protocols/P2.md", "invalid-lock protocols/P2.sha256"),
        (guard.LOCK, "invalid-lock benchmark/LOCK.sha256"),
        (guard.INVENTORY, "unverified-inventory"),
        ("retrieval/dev_results.tsv", "invalid-retrieval-freeze"),
        (guard.SELECTED, "invalid-generator-selection"),
        ("agent/models/qwen4.yaml", "invalid-model-family"),
    ],
)
def test_lock_or_decision_drift(full, path, reason):
    put(full, path, b"changed\n")
    assert reason in check(full, "full")["blocked"]


@pytest.mark.parametrize(
    "path,field,alias",
    [
        ("eval/judge.yaml", "family", "openai-gpt"),
        ("eval/judge.yaml", "requested_model", "Qwen-99"),
        ("eval/gemma.json", "relay_model", "provider/LFM-next"),
    ],
)
def test_judge_family_aliases_and_fallback(full, path, field, alias):
    config = json.loads((full / path).read_bytes())
    config[field] = alias
    put(full, path, config)
    seal(full, "protocols/P5.sha256", guard.JUDGES | {"protocols/P5.md"})
    assert "judge-family-overlap" in check(full, "full")["blocked"]


def test_oa_requires_pinned_ledger_and_exact_assets(full, monkeypatch):
    image = put(full, guard.IMAGE, b"\x89PNG synthetic")
    record = put(full, guard.RECORD, b"{}")
    ledger = f"path\tsha256\n{guard.IMAGE}\t{image}\n{guard.RECORD}\t{record}\n".encode()
    monkeypatch.setattr(guard, "RIGHTS_SHA", put(full, guard.RIGHTS, ledger))
    put(full, "docs/OA-demo.md", b"Synthetic example")
    put(full, "LICENSE-DATA", b"Synthetic license")
    assert not check(full, "full")["blocked"]
    put(full, guard.IMAGE, b"other")
    assert "unverified-example" in check(full, "full")["blocked"]
    put(full, guard.RIGHTS, ledger.replace(image.encode(), guard.sha(b"other").encode()))
    assert "missing-example-rights" in check(full, "full")["blocked"]


def test_only_the_frozen_container_bootstrap_has_a_reviewed_remote_home():
    from infra import release_guard as scanner

    payload = (scanner.ROOT / scanner.LAUNCHER).read_bytes()
    assert scanner.sha(payload) == scanner.LAUNCHER_SHA256
    assert scanner.content_issue(payload, set()) == "private-path"
    assert scanner.content_issue(payload, set(), name="copy.py") == "private-path"
    assert scanner.content_issue(payload, set(), name=scanner.LAUNCHER) is None
    assert scanner.content_issue(payload + b"\n", set(), name=scanner.LAUNCHER) == "private-path"
    assert (
        scanner.content_issue(payload, {scanner.sha(payload.strip())}, name=scanner.LAUNCHER)
        == "protected-fingerprint"
    )


def test_presentation_images_ship_only_with_pinned_bytes(full, monkeypatch):
    name = "paper/presentation/img/fig-2.png"
    image = b"\x89PNG\r\n\x1a\n\x00synthetic"
    monkeypatch.setitem(guard.PRESENTATION_IMAGES, name, guard.sha(image))
    put(full, name, image)
    assert name not in str(check(full, "full")["blocked"])
    put(full, name, image + b"changed")
    assert "unverified-presentation-image" in check(full, "full")["blocked"]
    put(full, "paper/presentation/img/other.png", image)
    assert "unexpected-file-type" in check(full, "full")["blocked"]
