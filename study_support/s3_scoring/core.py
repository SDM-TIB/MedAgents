"""S5 · Scoring · Local immutable runs, locked input validation and one-time test reservations.

The sealed question lock and every stored study run name their inputs by the study paths
(benchmark/…, corpus/…, eval/…). STUDY_NAMES maps each repository path to that name, and
`checked_run` accepts a stored study run through the locked map in protocols/P5-study-map.tsv.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import secrets
import subprocess
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "study_support"
PROGRAM = ("study_support/s1_judge", "study_support/s2_levels", "study_support/s3_scoring", "step4/s2_skill_comparison")
PROTOCOL = ROOT / "protocols/P5.md"
CONFIG_PATH = PACKAGE / "s1_judge/judge.yaml"
QUESTIONS = "step1/s6_question_set"
LOCK = f"{QUESTIONS}/LOCK.sha256"
PAGES = "step1/s1_split_dedup/pages.tsv"
STUDY_NAMES = {  # repository path -> name in the sealed lock and in stored study runs
    **{
        f"{QUESTIONS}/{name}": f"benchmark/{name}"
        for name in ("LOCK.sha256", "dev.jsonl", "test.jsonl", "evidence.tsv", "verification.tsv")
    },
    "step1/s2_document_families/families.tsv": "corpus/families.tsv",
    "step1/s1_split_dedup/documents.tsv": "corpus/documents.tsv",
    PAGES: "corpus/pages.tsv",
}
LOCAL = {study: path for path, study in STUDY_NAMES.items()}
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))  # JSON subset of YAML
SEED = CONFIG["seed"]
DIGEST = re.compile("[0-9a-f]{64}")
IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/+-]{0,255}")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def string(value):
    return isinstance(value, str) and bool(value.strip())


def local(name):
    """The repository path of a file that a study record names by its study path."""
    return LOCAL.get(name, name)


def recorded(hashes, path):
    """The digest a manifest holds for a repository path, under either name."""
    return hashes.get(path, hashes.get(STUDY_NAMES.get(path)))


def canonical(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def derive_seed(*parts):
    return int(digest(canonical([SEED, *parts]).encode())[:16], 16)


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "Duplicate JSON object key")
        result[key] = value
    return result


def loads(value):
    return json.loads(
        value,
        object_pairs_hook=_unique_pairs,
        parse_constant=lambda _: require(False, "Invalid JSON constant"),
    )


def read(path):
    return loads(Path(path).read_text(encoding="utf-8"))


def rows(path):
    with open(path, encoding="utf-8") as f:
        return [loads(line) for line in f if line.strip()]


def write(path, data):
    with open(path, "x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def write_rows(path, data):
    with open(path, "x", encoding="utf-8") as f:
        f.writelines(canonical(row) + "\n" for row in data)


def now():
    return datetime.now(UTC).isoformat(timespec="seconds")


def program_files():
    return [
        PROTOCOL,
        *sorted(
            p
            for folder in PROGRAM
            for p in (ROOT / folder).rglob("*")
            if p.suffix in {".py", ".yaml", ".html", ".json"} and not {"tests", "records"} & set(p.parts)
        ),
    ]


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


@contextmanager
def run(kind, inputs, parameters):
    """The journal is written even on an exception. Never log exception bodies."""
    run_id = "eval-" + kind + "-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    folder = ROOT / "runs" / (run_id + "-" + secrets.token_hex(5))
    files = sorted({Path(p) for p in [*inputs, *program_files()]})
    meta = {
        "version": "P5-1.3.1",
        "run_id": folder.name,
        "kind": kind,
        "started": now(),
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain")),
        "hardware": {"os": platform.platform(), "arch": platform.machine(), "cpus": os.cpu_count()},
        "python": platform.python_version(),
        "parameters": parameters,
        "seed": SEED,
        "protocol_sha256": sha(PROTOCOL),
        "inputs_sha256": {os.path.relpath(f, ROOT): sha(f) for f in files},
        "abort": None,
    }
    meta["logical_run_id"] = parameters.get("logical_run_id", folder.name)
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    print(folder.relative_to(ROOT), flush=True)
    write(folder / "start.json", meta)
    start = time.monotonic()
    try:
        yield folder
        for file in files:
            require(
                sha(file) == meta["inputs_sha256"][os.path.relpath(file, ROOT)],
                "Run input changed during evaluation",
            )
    except BaseException as exc:
        meta["abort"] = type(exc).__name__
        raise
    finally:
        if (folder / "raw.jsonl").exists():
            records = rows(folder / "raw.jsonl")
            meta["models"] = {
                "requested": sorted({a["requested_model"] for r in records for a in r["attempts"]}),
                "providers": sorted({a["provider"] for r in records for a in r["attempts"]}),
                "reported": sorted({r["model_version"] for r in records if string(r.get("model_version"))}),
                "upstreams": sorted({r["upstream"] for r in records if string(r.get("upstream"))}),
            }
        meta.update(
            finished=now(),
            seconds=time.monotonic() - start,
            outputs_sha256={
                str(f.relative_to(folder)): sha(f)
                for f in sorted(folder.rglob("*"))
                if f.is_file() and not f.is_symlink()
            },
        )
        write(folder / "manifest.json", meta)


def checked_run(folder, kind=None, *, interrupted=False):
    """A comparison or review must never silently combine changed inputs."""
    meta = read(folder / "manifest.json")
    expected_abort = "TransportInterrupted" if interrupted else None
    require(
        meta["abort"] == expected_abort
        and meta["run_id"] == folder.name
        and (not kind or meta["kind"] == kind),
        "Incomplete or wrong run",
    )
    for path, expected in meta["outputs_sha256"].items():
        file = folder / path
        require(
            file.is_relative_to(folder)
            and ".." not in file.parts
            and not file.is_symlink()
            and sha(file) == expected,
            "Altered run output",
        )
    study = None
    for path, expected in meta["inputs_sha256"].items():
        file = ROOT / local(path)
        if file.is_file() and sha(file) == expected:
            continue
        if study is None:
            # A stored study run names the evaluator by its study paths. The locked map vouches
            # for them only while every current file still matches protocols/P5-repo.sha256.
            from study_support.s3_scoring.study_map import study_code

            study = study_code()
        require(study.get(path) == expected, "Input or evaluation code changed since run")
    return meta


def locked_files(split, questions, pages):
    """Dev hashes only its own questions and the shared corpus and protocols."""
    require(split in {"dev", "test"}, "Unknown phase")
    qpath = f"benchmark/{split}.jsonl"
    require(
        not questions.is_symlink() and questions.resolve() == (ROOT / local(qpath)).resolve(),
        "Use the locked questions for this phase",
    )
    require(
        not pages.is_symlink() and pages.resolve() == (ROOT / PAGES).resolve(),
        "Use the locked page catalogue",
    )
    lock = ROOT / LOCK
    files = {}
    for line in lock.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        value, key = line.split(maxsplit=1)
        key = key.removeprefix("*").removeprefix("./")
        require(DIGEST.fullmatch(value) and key not in files, "Invalid or duplicate LOCK entry")
        files[key] = value
    required = {qpath, "corpus/families.tsv", "corpus/documents.tsv", "corpus/pages.tsv"}
    p1 = {x for x in files if re.fullmatch(r"protocols/P1[\w.-]*\.md", x)}
    require(p1, "Missing P1 protocol lock")
    required.update(p1)
    if split == "test":
        required.update({"benchmark/dev.jsonl", "benchmark/evidence.tsv", "benchmark/verification.tsv"})
    for key in sorted(required):
        require(
            key in files and sha(ROOT / local(key)) == files[key], f"Missing or changed lock entry: {key}"
        )
    return [lock, *(ROOT / local(key) for key in sorted(required))]


def validate_test_plan(plan_path, *, provider=CONFIG["provider"]):
    """Validate the entire administrative plan without creating a reservation."""
    from study_support.s1_judge.transport import registration

    require(plan_path, "Missing test plan")
    raw = Path(plan_path).read_bytes()
    plan = loads(raw)
    require(
        isinstance(plan, dict) and plan.get("judge_provider") == provider,
        "Wrong or missing registered test judge",
    )
    registered = registration(provider, plan.get("judge_fallback"))
    lock = ROOT / LOCK
    require(
        plan.get("lock_sha256") == sha(lock) and plan.get("protocol_sha256") == sha(PROTOCOL),
        "Wrong test lock or P5 version",
    )
    arms = plan.get("arms")
    comparisons = plan.get("comparisons")
    require(
        isinstance(arms, dict)
        and arms
        and isinstance(comparisons, dict)
        and all(re.fullmatch(r"[a-zA-Z0-9_-]+", key) for key in (*arms, *comparisons))
        and all(string(value) and DIGEST.fullmatch(value) for value in arms.values()),
        "Invalid test arm or comparison plan",
    )
    require(len(set(arms.values())) == len(arms), "Duplicate response hashes in test plan")
    seen = set()
    for pair in comparisons.values():
        require(
            isinstance(pair, dict)
            and set(pair) == {"baseline", "candidate", "skills"}
            and all(string(pair[k]) and pair[k] in arms for k in ("baseline", "candidate"))
            and pair["baseline"] != pair["candidate"]
            and type(pair["skills"]) is bool,
            "Invalid test comparison",
        )
        key = canonical(pair)
        require(key not in seen, "Duplicate comparison")
        seen.add(key)
    return plan, digest(raw), registered


def reserve_test(plan_path, arm, kind, expected, *, provider=CONFIG["provider"]):
    """Validate before pinning. Reserve before reading test contents for scoring."""
    require(plan_path and string(arm), "Test plan and arm ID required")
    plan, plan_hash, registered = validate_test_plan(plan_path, provider=provider)
    if kind == "score":
        require(arm in plan["arms"], "Arm not in test plan")
        require(sha(expected) == plan["arms"][arm], "Test responses differ from plan")
    else:
        require(
            kind == "compare" and arm in plan["comparisons"] and plan["comparisons"][arm] == expected,
            "Unregistered test comparison",
        )
    require(sha(plan_path) == plan_hash, "Test plan changed during validation")
    area = ROOT / "build/eval-seals" / plan["lock_sha256"]
    area.mkdir(mode=0o700, parents=True, exist_ok=True)
    pinned = area / "plan.sha256"
    try:
        write(pinned, plan_hash)
    except FileExistsError:
        require(read(pinned) == plan_hash, "Test plan already pinned with a different hash")
    write(area / f"{kind}-{arm}.json", {"reserved": now(), "arm": arm, "kind": kind})
    return registered


def checkpoint(folder, index, result, previous=None):
    """Write each completed blind decision once and compare it to its immutable prior record."""
    relative = Path("partials") / f"{index:08}.json"
    if previous and (previous / relative).is_file():
        require(read(previous / relative) == result, "Completed assessment changed during continuation")
    path = folder / relative
    path.parent.mkdir(mode=0o700, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        f.write(canonical(result) + "\n")
        f.flush()
        os.fsync(f.fileno())


def prior_run(previous, kind, resuming, *, provider=None, workers=None):
    """An interrupted run can have only one successor and shares its original request ceiling."""
    from study_support.s1_judge.parallel import settings
    from study_support.s1_judge.transport import profile, rejected, routes

    original = checked_run(previous, kind, interrupted=resuming)
    params = dict(original["parameters"])
    params["logical_run_id"] = original["logical_run_id"]
    raw = previous / "raw.jsonl"
    inputs = [previous / "manifest.json", raw]
    require(params["route"] == profile(params["provider"]), "Judge profile changed")
    routes(params)
    if params.get("plan"):
        plan = read(ROOT / params["plan"])
        require(
            plan.get("judge_provider") == params["judge_provider"]
            and plan.get("judge_fallback") == params["judge_fallback"],
            "Registered judge changed",
        )
    if resuming:
        pause = previous / "pause.json"
        inputs.append(pause)
        state = read(pause)
        journal = rows(raw)
        blocked = [
            [x["question_index"], x["local_task"]] for x in journal if rejected(x.get("error") or "")
        ]
        require(
            state["rejected"] == blocked
            and (state["reason"] == "operator_pause" or (blocked and rejected(state["reason"])))
            and all(
                x["candidate"] is None and x["attempts"] and x["error"] == x["attempts"][-1]["error"]
                for x in journal
                if rejected(x.get("error") or "")
            ),
            "No safely interrupted task",
        )
        require(
            sum(len(x["attempts"]) for x in journal) == state["attempts"] < params["max_calls"]
            and state["max_calls"] == params["max_calls"],
            "Original call limit exhausted",
        )
        route = provider or params["provider"]
        if route != params["provider"]:
            require(
                route == params["judge_fallback"]
                and params["judge_switch"] is None
                and rejected(state["reason"])
                and any(
                    x["error"] == state["reason"]
                    and x["provider"] == params["provider"]
                    and x["attempts"][-1]["provider"] == params["provider"]
                    for x in journal
                ),
                "Route change requires a registered fallback and explicit outage",
            )
            params["judge_switch"] = {
                "from": params["provider"],
                "to": route,
                "reason": state["reason"],
                "outage_run": previous.name,
                "pause_sha256": sha(pause),
                "manifest_sha256": sha(inputs[0]),
                "attempts_before_switch": state["attempts"],
            }
        params.update(
            settings(
                route, workers if workers is not None else params["workers"], params["max_calls"], live=True
            )
        )
        routes(params)
        seals = ROOT / "build/eval-seals/continuations"
        seals.mkdir(mode=0o700, parents=True, exist_ok=True)
        write(seals / f"{previous.name}.json", {"reserved": now(), "manifest": sha(inputs[0])})
        params["resume_of"] = previous.name
    else:
        params["replay_of"] = previous.name
    if params.get("plan"):
        inputs.append(ROOT / params["plan"])
    return params, inputs
