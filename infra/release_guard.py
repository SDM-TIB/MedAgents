"""Offline publication checks for a Git index or a separate public export."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import stat
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from itertools import chain
from pathlib import Path, PurePosixPath

import yaml

from corpus.pipeline import sources
from demo import IMAGE, RECORD, RIGHTS, RIGHTS_SHA

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = "docs/sources.tsv"
MANIFEST = "manifest.sha256"
LOCK = "benchmark/LOCK.sha256"
FROZEN = "retrieval/FROZEN.yaml"
SELECTED = "agent/models/SELECTED.yaml"
BENCHMARK = {"benchmark/" + p for p in ("dev.jsonl", "test.jsonl", "evidence.tsv", "verification.tsv")}
BENCHMARK_JSONL = {"benchmark/dev.jsonl", "benchmark/test.jsonl"}
CATALOG = {"corpus/" + p + ".tsv" for p in ("documents", "families", "pages")}
# Guideline page images in the presentation, published with the approval recorded in docs/RIGHTS.md.
# Only these exact bytes at these paths may ship. Any other binary stays blocked.
PRESENTATION_IMAGES = {
    "paper/presentation/img/esc-hf-2021-p0022.png": "fa62a650286d29f064c34a2f0ecc782990f66d78b31992ca0eeef8277b111331",
    "paper/presentation/img/esc-hf-main.png": "18b6feb2352a17a22b98d01b714519f2efba9a0e82a59093107bfdd8c73f7265",
    "paper/presentation/img/esc-hf-patient.png": "4fe337a2ffe6371c677f54fb4a8cff1d6d984b5b4165dc797ffbf07fa32ae492",
    "paper/presentation/img/esc-hf-supp.png": "122d20650398e45980f02e69b0a921899d9f0983e968800ac075134a3fe1db7a",
    "paper/presentation/img/esc-hf-update.png": "138383d0823d963288e77ba2c7bc4e507772bf38c569b30488ab7a733fcb8f9f",
    "paper/presentation/img/fig-2.png": "e9421c64f6f1f9f534ce7f4a78ed288b87d8a8498827b71570479f14f7a6d87f",
}
MODELS = {"qwen4", "inkling2", "lfm3", "astra"}
MODEL_FILES = {f"agent/models/{name}.yaml" for name in MODELS}
JUDGES = {"eval/judge.yaml", "eval/gemma.json"}
PRIVATE_PARTS = {
    "data",
    "build",
    "runs",
    "traces",
    "raw",
    "private",
    "scratchpad",
    "original-pdfs",
    "images",
    "ocr",
    "page_ocr",
    "3_page_transcriptions",
    ".git",
    ".local-backups",
    ".venv",
    ".ssh",
    ".aws",
    ".codex",
    "__pycache__",
    "node_modules",
}
TEXT_TYPES = {
    ".py",
    ".md",
    ".txt",
    ".json",
    ".jsonl",
    ".tsv",
    ".csv",
    ".yaml",
    ".yml",
    ".sql",
    ".html",
    ".js",
    ".cjs",
    ".mjs",
    ".css",
    ".toml",
    ".sh",
    ".in",
    ".lock",
    ".sha256",
    ".cff",
    ".tex",
}
ROOT_FILES = {"license", "license-data", "makefile", ".gitignore"}
CORPUS_PATH = re.compile(
    r"README\.md|figure-index\.md|LICENSE(?:-DATA)?|CITATION\.cff|Makefile|requirements\.txt|manifest\.sha256|"
    r"corpus/(?:schema\.sql|segments\.csv|(?:documents|families|pages)\.tsv)|"
    r"corpus/pipeline/(?:[A-Za-z0-9_][\w.-]*\.(?:py|sh|txt)|models\.json)|tests/test_[\w.-]+\.py"
)
PRIVATE_NAME = re.compile(
    r"\.env(?:\..*)?|\.netrc|\.npmrc|\.pypirc|id_(?:rsa|ed25519)|"
    r"(?:credentials?|secrets?|service[-_]account|auth|tokens?|responses?|traces?|raw_output)(?:\..*)?"
)
PRIVATE_PATH = re.compile(
    r"(?i)(?:^|[\s\x22\x27=:(\x60])(?:/(?:home|Users)/[^/\s]+/|/root/|[A-Z]:[\\/]+Users[\\/]+|"
    r"[f]ile:///[^\s]+|/(?:[^/\s]+/)+(?:runs|build|scratchpad|private)/)"
)
KEY = r"(?:[a-z0-9_-]*[_-])?(?:api[_-]?key|access[_-]?key(?:[_-]id)?|password|token|secret(?:[_-]key)?)"
SECRET = re.compile(
    r"(?i)-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----|"
    r"\b(?:sk-[a-z0-9_-]{16,}|gh[pousr]_[a-z0-9]{20,}|github_pat_[\w]{20,}|"
    r"AKIA[A-Z0-9]{16}|AIza[\w-]{25,}|xox[baprs]-[\w-]{12,})|"
    r"https?://[^/\s:@]+:[^/\s@]+@|\bBearer\s+[\w._~+/-]{10,}|"
    r"[?&](?:X-Amz-Signature|access_token|api_key|signature)=[\w%+.-]{6,}|"
    rf"\b{KEY}[\x22\x27]?\s*[:=]\s*[\x22\x27][A-Za-z0-9_./+~-]{{6,}}[\x22\x27]|"
    rf"(?m:^\s*(?:export[ \t]+)?{KEY}\s*[:=]\s*[A-Za-z0-9_./+~-]{{8,}}(?=[\s,}}]|$))"
)
OPAQUE = re.compile(
    r"(?i)%PDF-\d\.|<svg(?:\s|>)|data:[^,\s]{1,100};base64,[a-z0-9+/]{8,}|"
    r"version https://git-lfs\.github\.com/spec/v1|[A-Za-z0-9+/_-]{300,}"
)
DIGEST = re.compile(r"(?!0{64})[0-9a-f]{64}")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(ok):
    if not ok:
        raise ValueError("Invalid publication input")


def valid_path(name):
    path = PurePosixPath(name)
    return (
        bool(path.parts)
        and path.as_posix() == name
        and not path.is_absolute()
        and ".." not in path.parts
        and "\\" not in name
        and ":" not in name
        and name.isprintable()
    )


@dataclass
class Report:
    files: int = 0
    pending: set[str] = field(default_factory=set)
    blocked: Counter = field(default_factory=Counter)
    path_ids: dict[str, list[str]] = field(default_factory=dict)

    def reject(self, code, name=None):
        self.blocked[code] += 1
        if name is not None:
            examples = self.path_ids.setdefault(code, [])
            if len(examples) < 3:
                examples.append(sha(os.fsencode(name))[:12])

    def result(self):
        return {
            "files": self.files,
            "pending": sorted(self.pending),
            "blocked": self.blocked,
            "path_ids": self.path_ids,
        }


def path_issue(name, scope):
    if not valid_path(name):
        return "unsafe-path"
    path = PurePosixPath(name.lower())
    if (
        PRIVATE_PARTS.intersection(path.parts)
        or any(PRIVATE_NAME.fullmatch(part) for part in path.parts)
        or name.lower().startswith("evaluation/brink/evaluation/examples/")
        or SECRET.search(name)
    ):
        return "private-path"
    if scope == "corpus" and not CORPUS_PATH.fullmatch(name):
        return "outside-corpus-scope"
    if (
        path.suffix not in TEXT_TYPES
        and path.name not in ROOT_FILES
        and name != IMAGE
        and name not in PRESENTATION_IMAGES
    ):
        return "unexpected-file-type"
    return None


def directory_files(root):
    """Enumerate dotfiles too. Never traverse a symlink or an excluded subtree."""
    require(not root.is_symlink() and root.is_dir())

    def visit(directory):
        for path in directory.iterdir():
            if (
                path.is_symlink()
                or not path.is_dir()
                or path.name.lower() in PRIVATE_PARTS
                or PRIVATE_NAME.fullmatch(path.name.lower())
            ):
                yield path.relative_to(root).as_posix(), None
            else:
                yield from visit(path)

    yield from visit(root)


def git(*args):
    return subprocess.check_output(
        ["git", "--no-replace-objects", *args],
        cwd=ROOT,
        stderr=subprocess.DEVNULL,
        env={**os.environ, "GIT_NO_LAZY_FETCH": "1"},
    )


def index_files():
    files = []
    for row in git("ls-files", "--stage", "-z").split(b"\0"):
        if not row:
            continue
        header, name = row.split(b"\t", 1)
        mode, oid, stage = header.decode("ascii").split()
        require(mode in {"100644", "100755"} and stage == "0")
        files.append((name.decode("utf-8"), oid))
    return files


def regular_file(root, name):
    """Open each component without following links, including tracked parent directories."""
    fd = os.open(root, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in PurePosixPath(name).parts:
            child = os.open(part, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
            os.close(fd)
            fd = child
        require(stat.S_ISREG(os.fstat(fd).st_mode))
        with os.fdopen(fd, "rb", closefd=False) as stream:
            return stream.read()
    finally:
        os.close(fd)


def contained_values(text, *, allow_benchmark=False):
    """Inspect strings and trace fields even when a JSON object has been renamed."""
    decoder = json.JSONDecoder()
    offset = 0
    while True:
        start = re.compile(r"\s*").match(text, offset).end()
        if text[start : start + 1] not in {"{", "[", '"'}:
            break
        try:
            obj, offset = decoder.raw_decode(text, start)
        except ValueError:
            break
        stack = [obj]
        while stack:
            value = stack.pop()
            if isinstance(value, dict):
                if (
                    {"run_id", "question_id", "type", "seq"} <= value.keys()
                    or {"role", "content"} <= value.keys()
                    or (
                        not allow_benchmark
                        and {"question", "criteria", "answerable", "evidence"} <= value.keys()
                    )
                    or {"raw_output", "tool_result", "page_ocr", "ocr_text", "transcript"} & value.keys()
                ):
                    yield None
                stack.extend(value.values())
            elif isinstance(value, list):
                stack.extend(value)
            elif isinstance(value, str):
                yield value
    for block in re.finditer(r"(?ms)^\x60{3}[^\n]*\n(.*?)^\x60{3}", text):
        yield block[1]


# Reviewed deployment command in the immutable P1 launcher. The SSH directory
# belongs to the disposable container. No host paths or key bytes are stored in
# the file. Only that exact, separately checked version can match this rule.
LAUNCHER = "infra/vast.py"
LAUNCHER_SHA256 = "39d1ea12b70d3c57acbef40383fe527fb56475b123369d5af46017f199c94117"


def content_issue(raw, protected, *, name=None):
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeError:
        return "unexpected-binary"
    if re.search(r"[\x00-\x07\x0b\x0e-\x1f\x7f]", text) or raw.startswith(
        (b"PK\x03\x04", b"\x7fELF", b"GIF87a", b"GIF89a", b"RIFF")
    ):
        return "unexpected-binary"
    for part in chain((text,), contained_values(text, allow_benchmark=name in BENCHMARK_JSONL)):
        if part is None:
            return "private-trace"
        if PRIVATE_PATH.search(part):
            if name != LAUNCHER or sha(raw) != LAUNCHER_SHA256:
                return "private-path"
            # Continue checking the unchanged bytes against every content rule.
            others = [line for line in part.splitlines() if not line.lstrip().startswith("onstart=")]
            if PRIVATE_PATH.search("\n".join(others)):
                return "private-path"
        if SECRET.search(part):
            return "credential-pattern"
        if OPAQUE.search(part):
            return "embedded-file"
        payload = part.replace("\r\n", "\n").strip("\n").encode()
        if sha(payload) in protected or sha(payload + b"\n") in protected:
            return "protected-fingerprint"
    # Also catch a complete page in an otherwise unrelated note or source literal.
    for block in re.finditer(r'(?s)("""|\x27{3})(.*?)\1', text):
        if sha(block[2].encode()) in protected:
            return "protected-fingerprint"
    for block in text.replace("\r\n", "\n").split("\n\n"):
        data = block.strip("\n").encode()
        if sha(data) in protected or sha(data + b"\n") in protected:
            return "protected-fingerprint"
    return None


def hashes(raw):
    result = {}
    for line in raw.decode().splitlines():
        match = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)", line)
        require(match)
        digest, name = match.groups()
        name = name.removeprefix("./")
        require(valid_path(name) and name not in result and digest != "0" * 64)
        result[name] = digest
    require(result)
    return result


class UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep)
        require(len(mapping) == len(node.value))
        return mapping


def mapping(raw):
    obj = yaml.load(raw, Loader=UniqueLoader)
    require(isinstance(obj, dict))
    return obj


def unique_object(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs))
    return obj


def check_lock(name, files, digests, required, report, distinct_splits=False, exact=False):
    if name not in files:
        report.pending.add(name)
        return {}
    try:
        entries = hashes(files[name])
        require(required <= entries.keys())
        if exact:
            require(required == entries.keys())
        if distinct_splits:
            require(entries["benchmark/dev.jsonl"] != entries["benchmark/test.jsonl"])
        for path, digest in entries.items():
            require(digests.get(path) == digest)
        return entries
    except ValueError:
        report.reject("invalid-lock " + name)
        return {}


def check_judges(files, model_files, report):
    # Use the same family aliases as P5, independent of the candidate's code.
    from eval.decision import FAMILY

    def identities(config, required):
        result = set()
        for key in required:
            value = config[key]
            hits = {name for name, pattern in FAMILY.items() if re.search(pattern, value, re.IGNORECASE)}
            require(len(hits) == 1)
            result.update(hits)
        return result

    try:
        generators = set()
        for path in model_files:
            config = mapping(files[path])
            families = identities(config, ("name", "model_family", "model_id"))
            require(len(families) == 1 and config["name"] == PurePosixPath(path).stem)
            generators.update(families)
        judge = mapping(files["eval/judge.yaml"])
        primary = identities(
            judge, ("family", "requested_model", "expected_model_version", "openrouter_model")
        )
        fallback = identities(
            mapping(files["eval/gemma.json"]), ("hf_repo", "relay_model", "served_model_name")
        )
        if generators & (primary | fallback):
            report.reject("judge-family-overlap")
        require(len(primary) == len(fallback) == 1)
    except (ValueError, KeyError, TypeError, yaml.YAMLError):
        report.reject("invalid-model-family")


def check_decisions(files, digests, benchmark, report):
    if FROZEN not in files:
        report.pending.add(FROZEN)
    else:
        try:
            # P2 writes canonical JSON. YAML 1.1 can turn scientific notation into a string.
            cfg = json.loads(files[FROZEN], object_pairs_hook=unique_object)
            require(isinstance(cfg, dict))
            integrity = cfg.pop("integrity_sha256")
            serialized = json.dumps(
                cfg, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            )
            require(integrity == sha(serialized.encode()))
            require(
                cfg["schema"] == "cardiocite-p2-freeze-v1" and cfg["phase"] == "dev" and cfg["selected"]
            )
            require(cfg["dev_results_sha256"] == digests["retrieval/dev_results.tsv"])
            for key in ("paired_sha256", "evaluation_manifest_sha256", "index_sha256"):
                require(DIGEST.fullmatch(cfg[key]))
            inputs = cfg["inputs_sha256"]
            pinned = inputs["files"]
            require(CATALOG | {LOCK, "protocols/P2.md", "protocols/P2.sha256"} <= pinned.keys())
            require(pinned["benchmark/dev.jsonl"] == benchmark["benchmark/dev.jsonl"])
            require(DIGEST.fullmatch(pinned["build/corpus/corpus.sqlite"]))
            for path, digest in pinned.items():
                if path not in {"build/corpus/corpus.sqlite", "benchmark/dev.jsonl"}:
                    require(digests[path] == digest)
            code = {
                p: d
                for p, d in digests.items()
                if p.startswith("retrieval/") and p.endswith(".py") and "/tests/" not in p
            }
            require(inputs["code"] == code)
        except (ValueError, KeyError, TypeError, AttributeError, yaml.YAMLError):
            report.reject("invalid-retrieval-freeze")
    if SELECTED not in files:
        report.pending.add(SELECTED)
    else:
        try:
            cfg = mapping(files[SELECTED])
            require(
                cfg["split"] == "dev" and cfg["stage"] == "s3" and cfg["selected"] in MODELS - {"astra"}
            )
            path = "agent/models/" + cfg["selected"] + ".yaml"
            require(cfg["model_file_sha256"] == digests[path] and DIGEST.fullmatch(cfg["screen_sha256"]))
            model = mapping(files[path])
            require(all(cfg[key] == model[key] for key in ("model_id", "harness")))
        except (ValueError, KeyError, TypeError, yaml.YAMLError):
            report.reject("invalid-generator-selection")


def check_full(files, digests, report):
    if digests.get(INVENTORY) != sources.REGISTRY_SHA256:
        report.reject("unverified-inventory")
    p1 = {p for p in files if re.fullmatch(r"protocols/P1[\w.-]*\.md", p)} | {"protocols/P1.md"}
    benchmark = check_lock(
        LOCK,
        files,
        digests,
        BENCHMARK | CATALOG | p1 | {"protocols/P1.sha256"},
        report,
        distinct_splits=True,
    )
    model_files = MODEL_FILES | {
        p for p in files if re.fullmatch(r"agent/models/[^/]+\.yaml", p) and p != SELECTED
    }
    required = {
        1: p1 | CATALOG,
        2: {p for p in files if p.startswith("retrieval/") and p.endswith(".py") and "/tests/" not in p},
        3: model_files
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
        5: JUDGES
        | {
            p
            for p in files
            if p.startswith("eval/")
            and "/tests/" not in p
            and PurePosixPath(p).suffix in {".py", ".yaml", ".html", ".json"}
        },
    }
    for n, paths in required.items():
        check_lock(f"protocols/P{n}.sha256", files, digests, paths | {f"protocols/P{n}.md"}, report)
    check_judges(files, model_files, report)
    check_decisions(files, digests, benchmark, report)


def check_example(files, digests, report):
    if RIGHTS not in files and not any(p.startswith("corpus/sample_oa/") for p in files):
        return
    if (
        digests.get(RIGHTS) != RIGHTS_SHA
        or not files.get("docs/OA-demo.md")
        or not files.get("LICENSE-DATA")
    ):
        report.reject("missing-example-rights")
        return
    allowed = {
        r["path"]: r["sha256"] for r in csv.DictReader(io.StringIO(files[RIGHTS].decode()), delimiter="\t")
    }
    assets = {p: h for p, h in digests.items() if p.startswith("corpus/sample_oa/")}
    if assets != allowed or set(allowed) != {IMAGE, RECORD}:
        report.reject("unverified-example")


def inspect(root, entries, scope, protected, *, index=False):
    report = Report()
    files, digests = {}, {}
    for name, oid in entries:
        report.files += 1
        issue = path_issue(name, scope)
        if issue:
            report.reject(issue, name)
            continue
        try:
            raw = git("cat-file", "blob", oid) if index else regular_file(root, name)
        except (ValueError, OSError, subprocess.SubprocessError):
            report.reject("unreadable-or-linked-file", name)
            continue
        digest = sha(raw)
        if digest in protected:
            report.reject("protected-fingerprint", name)
        elif name in PRESENTATION_IMAGES:
            if digest != PRESENTATION_IMAGES[name]:
                report.reject("unverified-presentation-image", name)
        elif name != IMAGE and (issue := content_issue(raw, protected, name=name)):
            report.reject(issue, name)
        files[name], digests[name] = raw, digest
    if not files:
        report.reject("empty-payload")
    if scope == "corpus" or MANIFEST in files:
        check_lock(MANIFEST, files, digests, files.keys() - {MANIFEST}, report, exact=True)
    if scope == "full":
        check_example(files, digests, report)
        check_full(files, digests, report)
    return report.result()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, help="check this directory instead of Git")
    parser.add_argument("--scope", choices=("full", "corpus"), default="full")
    parser.add_argument("--inspect", action="store_true", help="report pending locks during development")
    args = parser.parse_args(argv)
    if args.scope == "corpus" and not args.candidate:
        parser.error("--scope corpus requires --candidate DIR")
    try:
        # Empty transcripts share the universal empty-file hash with package initializers.
        protected = {item.sha for item in sources.registry().values() if item.size}
        if args.candidate:
            snapshots = {
                "candidate": inspect(args.candidate, directory_files(args.candidate), args.scope, protected)
            }
        else:
            entries = index_files()
            snapshots = {
                "index": inspect(ROOT, entries, args.scope, protected, index=True),
                "tracked": inspect(ROOT, entries, args.scope, protected),
            }
            require(entries == index_files())
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RecursionError,
        sources.CheckError,
        subprocess.SubprocessError,
    ):
        snapshots = {"audit": Report(blocked=Counter({"incomplete-scan": 1})).result()}
    blocked = any(r["blocked"] for r in snapshots.values())
    pending = any(r["pending"] for r in snapshots.values())
    passed = not (blocked or pending or args.inspect)
    print(
        json.dumps(
            {"scope": args.scope, "inspection": args.inspect, "passed": passed, "snapshots": snapshots},
            sort_keys=True,
        )
    )
    return int(blocked or (pending and not args.inspect))


if __name__ == "__main__":
    raise SystemExit(main())
