"""Export the public files of the complete study from the committed snapshot.

The export is local and offline. It is written to a new directory below build/ and is never
uploaded. Only paths on the positive list are read from Git. Withheld paths are skipped by
name, so their blobs are never opened. Nothing is kept unless the unchanged release guard
passes on the staged files.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

from corpus.pipeline import sources
from infra import release_guard as guard
from infra.corpus_release import write_tree
from paper import build as paper_build

NAME = "CardioCite-Study"
SHIP = "ship"
FILE_MODES = {"100644", "100755"}
EXECUTABLE = "100755"

# The positive list. Source code and prose are accepted by location.
# Every other file is named individually, so a new data file always needs a visible decision.
PART = r"[A-Za-z0-9_][A-Za-z0-9_-]*"
PACKAGES = r"(?:agent|benchmark|corpus|demo|eval|infra|paper|retrieval|tests)"
SHIPPED_BY_LOCATION = re.compile(
    rf"{PACKAGES}/(?:{PART}/)*(?:{PART}\.py|README\.md)"
    rf"|(?:docs|protocols)/{PART}\.md"
    rf"|protocols/{PART}\.sha256"
    rf"|paper/tables/{PART}\.(?:tsv|md)"
    rf"|agent/\.agents/skills/(?:{PART}\.py|writing-for-(?:experts|patients)/SKILL\.md)"
)
SHIPPED_BY_NAME = frozenset(
    {
        ".gitignore",
        "CITATION.cff",
        "LICENSE",
        "LICENSE-DATA",
        "Makefile",
        "README.md",
        "pyproject.toml",
        "uv.lock",
        "agent/harness/adapters/codex_sdk_runner.mjs",
        "agent/harness/budget.yaml",
        "agent/harness/package-lock.json",
        "agent/harness/package.json",
        "agent/harness/requirements-sandbox.txt",
        "agent/harness/requirements.lock.txt",
        "agent/harness/requirements.txt",
        "agent/harness/setup.sh",
        "agent/harness/tests/models/pi-lfm3-text.yaml",
        "agent/harness/tests/models/pi-vision-probe.yaml",
        "agent/models/SELECTED.yaml",
        "agent/models/astra.yaml",
        "agent/models/inkling2.yaml",
        "agent/models/lfm3.yaml",
        "agent/models/qwen4.yaml",
        "benchmark/LOCK.sha256",
        "corpus/compare/directive.txt",
        "corpus/documents.tsv",
        "corpus/families.tsv",
        "corpus/native/instruction.txt",
        "corpus/pages.tsv",
        "corpus/pipeline/caption.txt",
        "corpus/pipeline/editor.txt",
        "corpus/pipeline/figure_ocr.txt",
        "corpus/pipeline/merge.txt",
        "corpus/pipeline/models.json",
        "corpus/pipeline/proof.txt",
        "corpus/pipeline/requirements-gpu.txt",
        "corpus/pipeline/requirements-portable.txt",
        "corpus/pipeline/schema-example.txt",
        "corpus/pipeline/setup_ocr.sh",
        "corpus/sample_oa/abstract.json",
        "corpus/sample_oa/abstract.png",
        "corpus/schema.sql",
        "corpus/segments.csv",
        "demo/page/page.css",
        "demo/page/page.html",
        "demo/page/page.js",
        "demo/tests/check_site.cjs",
        "demo/tests/check_view.cjs",
        "demo/view.html",
        "docs/OA-rights.tsv",
        "docs/corpus-data-notice.txt",
        "docs/sources.tsv",
        "eval/clinician_form/review.html",
        "eval/gemma.json",
        "eval/judge.yaml",
        "eval/tests/check_form.cjs",
        "infra/gemma/checkpoint.json",
        "infra/lfm/checkpoint.json",
        "infra/lfm/requirements.in",
        "infra/lfm/requirements.lock",
        "infra/refine/qwen/checkpoint.json",
        "infra/refine/qwen/requirements.in",
        "infra/refine/qwen/requirements.lock",
        "infra/retrieval_gpu/worker.sh",
        "infra/umls/protocol.md",
        "infra/umls/requirements.txt",
        "infra/umls/schema.sql",
        "infra/umls/setup.sh",
        "paper/provenance.json",
        "paper/deck.css",
        "paper/edition.json",
        "paper/diagnostics.json",
        "paper/spec.example.json",
        "paper/spec.json",
        "protocols/P1-inspection.tsv",
        "retrieval/FROZEN.yaml",
        "retrieval/dev_results.tsv",
        "retrieval/gpu/requirements.lock.txt",
        "retrieval/gpu/vast_setup.sh",
    }
)

# Committed paths that stay private, each with its reason. A withheld path wins over the positive list.
WITHHELD = {
    "benchmark payload, clearance pending": re.compile("|".join(map(re.escape, sorted(guard.WITHHELD)))),
    "upstream BRINK material, outside the study software": re.compile(r"evaluation/.+"),
    "working log, individual review pending": re.compile(r"Experiment-Log\.md"),
    "evidence chain, separate rights decision": re.compile(r"paper/evidence_chain\.tsv"),
    "LaTeX table, belongs to the manuscript": re.compile(rf"paper/tables/{PART}\.tex"),
}

# The complete study cannot be exported without these files.
PROTOCOL_LOCKS = (
    "P1",
    "P1-compare",
    "P1-design",
    "P1-figures",
    "P1-merge",
    "P1-native",
    "P2",
    "P3",
    "P4",
    "P5",
    "captions",
    "figure-ocr",
    "umls-dev",
)
LOCKS = frozenset({guard.LOCK, *(f"protocols/{name}.sha256" for name in PROTOCOL_LOCKS)})
DECISIONS = frozenset({guard.FROZEN, "retrieval/dev_results.tsv", guard.SELECTED})
REQUIRED = (
    LOCKS
    | DECISIONS
    | {
        "README.md",
        "LICENSE",
        "LICENSE-DATA",
        "Makefile",
        "pyproject.toml",
        "uv.lock",
        "docs/RIGHTS.md",
        "docs/release-check.md",
        "docs/reproduction.md",
        "docs/sources.tsv",
        "docs/study-release.md",
        "infra/release_guard.py",
        "infra/study_release.py",
        "infra/study_design.py",
        "infra/study_run.py",
        "infra/study_eval.py",
        "paper/provenance.json",
    }
)


class ExportError(ValueError):
    """The export stopped. The message names repository paths or finding codes, never file contents."""


def stop_if(paths, problem):
    paths = sorted(paths)
    if paths:
        more = f" and {len(paths) - 8} more" if len(paths) > 8 else ""
        raise ExportError(f"{problem}: {', '.join(paths[:8])}{more}")


def decision(path):
    """Return SHIP, the reason a path stays private, or None when nobody has decided yet."""
    for reason, pattern in WITHHELD.items():
        if pattern.fullmatch(path):
            return reason
    if path in SHIPPED_BY_NAME or SHIPPED_BY_LOCATION.fullmatch(path):
        return SHIP
    return None


def snapshot():
    """Name every file of HEAD with its mode and object ID. Reads tree objects only."""
    commit = guard.git("rev-parse", "--verify", "HEAD^{commit}").decode().strip()
    entries = {}
    for row in guard.git("ls-tree", "-r", "-z", "--full-tree", commit).split(b"\0"):
        if row:
            header, name = row.split(b"\t", 1)
            mode, _, oid = header.decode("ascii").split()
            entries[name.decode("utf-8")] = (mode, oid)
    return commit, entries


def select(entries):
    """Choose the blobs to read and count the withheld paths. Opens no file."""
    shipped, withheld, undecided = {}, Counter(), []
    for path, entry in sorted(entries.items()):
        verdict = decision(path)
        if verdict is None:
            undecided.append(path)
        elif verdict == SHIP:
            shipped[path] = entry
        else:
            withheld[verdict] += 1
    stop_if(undecided, "No release decision for")
    stop_if(REQUIRED - shipped.keys(), "The complete study requires")
    # A renamed copy shares the object ID of its original. Refuse it before reading anything.
    sealed = {oid for path, (_, oid) in entries.items() if path in guard.WITHHELD}
    stop_if(
        (
            path
            for path, (mode, oid) in shipped.items()
            if mode not in FILE_MODES or oid in sealed or guard.path_issue(path, "full")
        ),
        "Listed for release but not publishable",
    )
    return shipped, withheld


def in_checkout(path, raw):
    try:
        return guard.regular_file(guard.ROOT, path) == raw
    except (OSError, ValueError):
        return False


def contents(shipped):
    """Read the selected blobs. The checkout that runs the checks must hold the same bytes."""
    files = {path: guard.git("cat-file", "blob", oid) for path, (_, oid) in shipped.items()}
    stop_if(
        (path for path, raw in files.items() if not in_checkout(path, raw)),
        "Check out the exported commit. The working copy differs for",
    )
    return files


def check_lists(files):
    """Every shipped checksum list must hold inside the export.

    Lines for the withheld benchmark payloads stay in place and cannot be verified here.
    """
    for name in sorted(files):
        if not name.endswith(".sha256"):
            continue
        try:
            entries = guard.hashes(files[name])
        except ValueError:
            raise ExportError(f"{name} is not a valid checksum list") from None
        stop_if(
            (
                path
                for path, digest in entries.items()
                if path not in guard.WITHHELD and (path not in files or guard.sha(files[path]) != digest)
            ),
            f"{name} does not match the snapshot for",
        )


def check_builder(files):
    """Keep the supplied controls and the exact code that produced their edition together."""
    record = json.loads(files["paper/provenance.json"])
    outputs = record.get("outputs_sha256", {})
    if "diagnostics.json" not in outputs and "paper/diagnostics.json" not in files:
        return
    builder = record.get("builder", {})
    code = builder.get("code_sha256")
    if not code or not isinstance(code, dict):
        raise ExportError("Missing table builder digests")
    expected = {
        **code,
        "paper/spec.json": builder.get("spec_sha256"),
        "paper/diagnostics.json": outputs.get("diagnostics.json"),
    }
    stop_if(
        (
            name
            for name, digest in expected.items()
            if name not in files or guard.sha(files[name]) != digest
        ),
        "The table edition differs from the software export",
    )


def manifest(files):
    return "".join(f"{guard.sha(raw)}  {name}\n" for name, raw in sorted(files.items())).encode()


def destination(out, commit):
    """Accept only a new directory inside the ignored build area of this checkout."""
    area = (guard.ROOT / "build").resolve()
    dest = Path(out).absolute() if out else area / "release" / f"study-{commit[:12]}"
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f"{dest.name} already exists. An export is never replaced")
    if area not in dest.resolve().parents:
        raise ExportError("Write the export to a new directory below build/")
    return dest.resolve()


def archive(root, filename, files, executable):
    """Pack the checked tree into a byte-reproducible ZIP: sorted names, fixed time, no compression."""
    names = [f"{NAME}/{name}" for name in sorted(files)]
    with zipfile.ZipFile(filename, "x", compression=zipfile.ZIP_STORED) as target:
        for name, data in sorted(files.items()):
            if guard.regular_file(root, name) != data:
                raise ExportError(f"Staged file changed while packing {name}")
            info = zipfile.ZipInfo(f"{NAME}/{name}", (1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = (0o100755 if name in executable else 0o100644) << 16
            target.writestr(info, data)
    with zipfile.ZipFile(filename) as packed:
        if (
            packed.testzip()
            or packed.namelist() != names
            or any(packed.read(f"{NAME}/{name}") != raw for name, raw in files.items())
        ):
            raise ExportError("Archive check failed")


def build(out=None):
    """Stage, check and keep one export of HEAD. Returns its directory and the record written there."""
    commit, entries = snapshot()
    dest = destination(out, commit)
    shipped, withheld = select(entries)
    files = contents(shipped)
    check_lists(files)
    check_builder(files)
    files[guard.MANIFEST] = manifest(files)
    executable = {path for path, (mode, _) in shipped.items() if mode == EXECUTABLE}
    # Empty transcripts share the universal empty-file hash with package initializers.
    protected = {item.sha for item in sources.registry().values() if item.size}
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "artifact"
        stage.mkdir()
        root = stage / NAME
        write_tree(root, files)
        for name in executable:
            (root / name).chmod(0o755)
        checks = guard.inspect(root, guard.directory_files(root), "full", protected)
        if checks["pending"] or checks["blocked"]:
            raise ExportError("The release guard blocks this export: " + json.dumps(checks, sort_keys=True))
        tables = paper_build.check(root / "paper")
        if tables["status"] != "verified":
            raise ExportError("The paper tables are a draft. Export verified tables only")
        output = stage / (NAME + ".zip")
        archive(root, output, files, executable)
        record = {
            "commit": commit,
            "files": len(files),
            "manifest_sha256": guard.sha(files[guard.MANIFEST]),
            "archive_sha256": guard.sha(output.read_bytes()),
            "withheld": dict(sorted(withheld.items())),
            "tables": {"verified": tables["verified"], "absent": tables["absent"]},
            "checks": checks,
        }
        (stage / "checks.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        (stage / "archive.sha256").write_text(record["archive_sha256"] + "  " + output.name + "\n")
        stage.rename(dest)
    return dest, record


def review():
    """List the decision for every committed path. Reads tree names only, never a blob."""
    _, entries = snapshot()
    rows = [(decision(path) or "undecided", path) for path in sorted(entries)]
    rows += [("required but absent", path) for path in sorted(REQUIRED - entries.keys())]
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, help="new directory below build/. Default: build/release/study-<commit>"
    )
    parser.add_argument(
        "--list", action="store_true", help="print the decision for every committed path and stop"
    )
    args = parser.parse_args(argv)
    try:
        if args.list:
            rows = review()
            print("".join(f"{verdict}\t{path}\n" for verdict, path in rows), end="")
            return int(any(verdict in ("undecided", "required but absent") for verdict, _ in rows))
        dest, record = build(args.out)
    except (ValueError, OSError, sources.CheckError, subprocess.SubprocessError) as exc:
        print(f"Study export stopped. {exc}", file=sys.stderr)
        return 2
    print("Release directory", dest)
    print(json.dumps(record, sort_keys=True))
    return 0


if __name__ == "__main__":
    os.umask(0o077)
    raise SystemExit(main())
