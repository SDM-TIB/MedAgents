"""Rebuild the step 1 benchmark from authorized local inputs and archived replies.

Run as a separate process with python -m infra.replay_questions. No credentials,
network or model runtime are needed. Never run this module to select a search
configuration. Its only observable results are counts and file digests.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import io
import json
import os
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from benchmark.resolve_brink import TSV_PATH, ZIP_PATH, build
from infra.record import ROOT, run, sha, write

# Pin the acquisition, rather than picking the newest local run. These two
# identifiers also occur inside the candidate records covered by the lock.
MAIN = ROOT / "runs/questions-20261213T204144Z-main"
FIGURES = ROOT / "runs/questions-figures-20261213T210146Z-main"
SPLIT = ROOT / "runs/20261213T224517Z-split-19329af2ee"
LOCK = ROOT / "benchmark/LOCK.sha256"
STAGES = ("05_verbalize", "07_closed_book", "08_judge")


def require(ok, label):
    """Report only a stage, count or file label. Prompts can contain licensed text."""
    if not ok:
        raise ValueError(f"Question replay mismatch: {label}")


def load(path):
    return json.loads(path.read_bytes())


def offline(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
        raise RuntimeError("The question replay has no network transport")


def verify_attempts(records, body, meta):
    """Bind the complete generated request to the stored response, including retries."""
    expected = dict(body)
    for i, record in enumerate(records, 1):
        require(record["attempt"] == i and record["meta"] == meta, "attempt metadata")
        wire = json.dumps(expected, sort_keys=True, ensure_ascii=False).encode()
        require(record["request"] == expected, "model, parameters or messages")
        require(record["request_sha256"] == digest(wire), "request digest")
        response = record["response"]
        choice = (response.get("choices") or [{}])[0]
        content = choice.get("message", {}).get("content")
        ok = record["status"] == 200 and bool(content) and "error" not in response
        require(record["ok"] == ok and record["content"] == content, "reply")
        require(not ok or i == len(records), "extra attempt after success")
        # A truncated reply can trigger one larger completion allowance. Rebuild
        # that request from the original policy, never from the next log entry.
        if record["status"] == 200 and choice.get("finish_reason") == "length":
            require(i == len(records) or expected["max_tokens"] == body["max_tokens"], "second escalation")
            expected["max_tokens"] *= 3
    return records[-1]


def digest(data):
    return hashlib.sha256(data).hexdigest()


class Archive:
    """Consume each logged job once. A missing reply may never fall back to a live provider."""

    def __init__(self, source):
        self.pending = {}
        self.counts = {}
        for stage in STAGES:
            grouped = defaultdict(list)
            with (source / stage / "raw.jsonl").open(encoding="utf-8") as lines:
                for line in lines:
                    item = json.loads(line)
                    grouped[item["request_id"]].append(item)
            self.pending[stage] = dict(grouped)
            self.counts[stage] = {"jobs": len(grouped), "attempts": sum(map(len, grouped.values()))}

    def respond(self, client, jobs):
        stage = client.raw_path.parent.name
        replies = {}
        for key, body, metadata in jobs:
            attempts = self.pending[stage].pop(key, None)
            require(attempts and len(attempts) <= client.max_attempts, stage + " missing or repeated job")
            replies[key] = verify_attempts(attempts, body, metadata)
            client._sent += len(attempts)
            require(client._sent <= client.max_requests, stage + " request ceiling")
        return replies


def candidates(common, program, source, work):
    """Execute the frozen pipeline, substituting only its input/output boundaries."""
    recorded = load(source / "manifest.json")
    archive = Archive(source)
    is_figure = source == FIGURES
    target = work / ("question_figures" if is_figure else "questions")
    primary = work / "questions"
    args = [program.__file__, "--tag", "main"]
    if not is_figure:
        args += [
            "--input",
            str(work / "brink/resolved_candidates.jsonl"),
            "--tsv",
            str(TSV_PATH),
            "--out",
            str(target),
        ]

    # Run identifiers are part of the serialized evidence. Use the recorded
    # timestamp only for the name of the temporary directory. The enclosing
    # replay manifest always carries today's actual start and finish times.
    stamp = dt.datetime.strptime(source.name.split("-")[-2], "%Y%m%dT%H%M%SZ").replace(tzinfo=dt.UTC)
    clock = SimpleNamespace(datetime=SimpleNamespace(now=lambda tz: stamp), timezone=dt.timezone)

    def new_run(tag):
        folder = work / source.name
        folder.mkdir()
        return folder

    def serve(client, jobs):
        return archive.respond(client, jobs)

    with contextlib.ExitStack() as stack:

        def replace(obj, name, value):
            stack.enter_context(patch.object(obj, name, value))

        replace(sys, "argv", args)
        replace(common, "RUNS", work)
        replace(common, "new_run_dir", new_run)
        replace(common, "fetch_model_metadata", lambda ids: recorded["models"])
        replace(common.LLMClient, "run", serve)
        replace(common, "_load_key", lambda: require(False, "credential access"))
        if is_figure:
            replace(program, "dt", clock)
            replace(program, "BUILD_FIG", target)
            replace(program, "MAIN_CANDIDATES", primary / "candidates.jsonl")
            replace(program, "MAIN_META", primary / "candidates.meta.json")
        with contextlib.redirect_stdout(io.StringIO()):
            program.main()

    require(not any(archive.pending.values()), "unconsumed jobs")
    fresh = load(work / source.name / "manifest.json")
    for key in ("config", "protocol", "prompt_sha256", "style_examples_loaded", "outputs_sha256"):
        require(recorded[key] == fresh[key], source.name + " " + key)
    for key, value in recorded["inputs"].items():
        if key.endswith("_sha256"):
            require(fresh["inputs"][key] == value, key)
    return {"requests": archive.counts, "outputs": fresh["outputs_sha256"]}


def partition(work, original_database):
    """Rejoin both candidate streams with the original page reviews and gap probes."""
    from benchmark.construct import split
    from benchmark.verification import gaps, rescan

    out = work / "benchmark"
    out.mkdir()
    scratch = work / "partition"
    scratch.mkdir()

    # Replay the original negative-control scan against the exact page edition
    # used at assignment. Later caption metadata must not change this decision.
    with (
        patch.object(gaps, "DB", original_database),
        patch.object(rescan, "DB", original_database),
        patch.object(split, "OUT", out),
        patch.object(split, "CANDIDATES", work / "questions/candidates.jsonl"),
        patch.object(split, "FIGURES", work / "question_figures/candidates.jsonl"),
        patch.object(split, "run", lambda *args: contextlib.nullcontext(scratch)),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        split.lock_stage()

    # The original writer sorts by full path. The temporary root sorts after
    # protocols/, whereas benchmark/ sorts before it. Restore the relative names
    # first, then sort. Every digest, line and duplicate still has to match.
    prefix = str(out.relative_to(ROOT)) + "/"
    entries = []
    for line in (out / LOCK.name).read_text().splitlines():
        checksum, name = line.split("  ", 1)
        if name.startswith(prefix):
            name = "benchmark/" + name.removeprefix(prefix)
        entries.append((name, checksum))
    recreated = "".join(f"{h}  {name}\n" for name, h in sorted(entries))
    require(recreated.encode() == LOCK.read_bytes(), "benchmark lock")
    for name in ("summary.json", "gap-confirmation.json", "assignment.json"):
        require(sha(scratch / name) == sha(SPLIT / name), name)
    return load(scratch / "summary.json")


def caption_check(active, receipt):
    """Repeat the registered lexical veto after caption enrichment, without reallocating anything."""
    from benchmark.verification import gaps

    require(sha(active) == load(receipt)["active_sha256"], "caption edition")
    registry, _ = gaps.build()
    checks = load(SPLIT / "gap-confirmation.json")
    retained = [row for row in checks if row["retained"]]
    require(
        len(retained) == load(SPLIT / "summary.json")["overall"]["pairs_by_origin"]["gap"],
        "gap denominator",
    )
    hits = 0
    for row in retained:
        terms = {key: sorted(values) for key, values in row["rescan"]["terms"].items()}
        hits += int(gaps.probe(registry, terms)["target_pages"] > 0)
    require(hits == 0, "registered intervention in current caption edition")
    return {"gaps": len(retained), "gaps_with_target_hit": hits}


def main():
    sys.addaudithook(offline)
    if len(sys.argv) != 1:
        raise SystemExit("Run python -m infra.replay_questions without arguments.")
    # The acquisition programs use sibling imports because they also run as
    # stand-alone files. Resolve these only in this dedicated replay process.
    sys.path.insert(0, str(ROOT / "benchmark/construct"))
    import common
    import figure_seeds
    import pipeline

    activation = ROOT / "build/astra-native-v1/installed.json"
    frozen = load(SPLIT / "manifest.json")["inputs_sha256"]
    require(sha(activation) == frozen[str(activation.relative_to(ROOT))], "activation record")
    database = ROOT / "build/corpus/editions" / (frozen["build/corpus/corpus.sqlite"] + ".sqlite")
    require(sha(database) == frozen["build/corpus/corpus.sqlite"], "question edition")
    for line in LOCK.read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        require(sha(ROOT / name) == expected, name)

    active = ROOT / "build/corpus/corpus.sqlite"
    receipt = ROOT / "build/caption-edition/installed.json"
    inputs = [
        active,
        receipt,
        SPLIT / "gap-confirmation.json",
        SPLIT / "assignment.json",
        SPLIT / "summary.json",
        Path(__file__),
        ROOT / "benchmark/resolve_brink.py",
        TSV_PATH,
        ZIP_PATH,
        LOCK,
        common.OCR_MANIFEST,
        common.STYLE_DOCX,
        SPLIT / "manifest.json",
        activation,
        database,
    ]
    for source in (MAIN, FIGURES):
        inputs += [source / "manifest.json", *(source / s / "raw.jsonl" for s in STAGES)]
    with run("question-replay", inputs, {"mode": "offline", "network": False}) as folder:
        # Keep the new record small. All licensed intermediate bytes disappear
        # with this temporary directory, even if a comparison fails.
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            work = Path(temp)
            resolved = build(TSV_PATH, ZIP_PATH, work / "brink", study=True)
            result = {
                "brink": {k: resolved[k] for k in ("total_rows", "candidates_total", "discarded_total")}
            }
            for source, program in ((MAIN, pipeline), (FIGURES, figure_seeds)):
                result[source.name] = candidates(common, program, source, work)
            result["partition"] = partition(work, database)
            result["caption_check"] = caption_check(active, receipt)
            result["lock_sha256"] = sha(LOCK)
        write(folder / "validation.json", result)
        print(json.dumps(result["partition"]["overall"], sort_keys=True))


if __name__ == "__main__":
    os.umask(0o077)
    main()
