"""Verify or recover the private byte-exact CardioCite input tree.

The public registry has no addresses or transcribed content. Only the operator's
private map can trigger a download. This module never executes recovered files.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import http.client
import io
import ipaddress
import json
import os
import platform
import re
import secrets
import shutil
import socket
import ssl
import stat
import subprocess
import sys
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

from core.paths import ROOT, CATALOG_REL
REGISTRY = ROOT / "step1/s1_split_dedup/sources.tsv"
REGISTRY_SHA256 = "eac8da0ddb0bf15588f1701143000ac03db29fee85504096644450518a35a524"
CATALOG = ("segments.csv", "documents.tsv", "pages.tsv", "families.tsv")
HEADER = ("asset_id", "bytes", "sha256", "redistribution")
DIGEST = re.compile(r"[a-f0-9]{64}")
PAGE = re.compile(r"[a-f0-9]{64}_p[0-9]{4}")
FIXED = {
    "ocr:manifest": "ocr/INPUT_MANIFEST.json",
    "ocr:index": "ocr/pages.jsonl",
    "ocr:gzip": "ocr/pages.jsonl.gz",
    "aux:viewer": "ocr/Leitlinien.html",
    "aux:template": "ocr/viewer.template.html",
    "aux:viewer-script": "ocr/build_ocr_viewer.py",
    "aux:diagram-script": "ocr/render_ocr_diagrams.py",
}
EXPECTED = {"pdf": 204, "webp": 2780, "transcript": 2780, "ocr": 3, "svg": 77, "aux": 4}
CHUNK = 1024**2


class CheckError(Exception):
    """Only trusted, non-sensitive descriptions may reach the console."""


def require(condition, message):
    if not condition:
        raise CheckError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class Asset:
    key: str
    size: int
    sha: str

    @property
    def kind(self):
        return self.key.partition(":")[0]

    @property
    def name(self):
        return self.key.partition(":")[2]

    def relative(self, transcripts):
        if self.key in FIXED:
            return Path(FIXED[self.key])
        if self.kind == "pdf" and DIGEST.fullmatch(self.name):
            return Path("original-pdfs", self.name + ".pdf")
        if self.kind == "webp" and PAGE.fullmatch(self.name):
            return Path("images", self.name + ".webp")
        if self.kind == "transcript" and PAGE.fullmatch(self.name):
            return transcripts[self.name]
        if self.kind == "svg" and DIGEST.fullmatch(self.name):
            return Path("ocr/ocr-diagrams", self.name + ".svg")
        raise CheckError("Invalid asset identifier")


def transcript_paths(manifest, entries):
    """Read the verified private manifest. Never use a free-form input path."""
    items = json.loads(manifest.read_bytes())["pages"]
    paths = {}
    for item in items:
        doc, index = item["document_id"], item["page_number"]
        key = item["document_key"]
        require(
            DIGEST.fullmatch(doc) and type(index) is int and 1 <= index <= 9999,
            "Invalid transcript coordinates",
        )
        require(
            re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*", key) and key.endswith("_" + doc[:12]),
            "Invalid transcript directory",
        )
        pid = f"{doc}_p{index:04d}"
        path = Path("3_page_transcriptions/data", key, f"page_{index:04d}.md")
        require(
            item["page_id"] == pid and path.as_posix() == item["artifact_path"] and pid not in paths,
            "Transcript path or page mismatch",
        )
        if entries is not None:
            ref = entries["transcript:" + pid]
            require(
                item["artifact_sha256"] == ref.sha and item["input_bytes"] == ref.size,
                "Transcript manifest differs from the public inventory",
            )
        paths[pid] = "ocr" / path
    if entries is not None:
        require(
            set(paths) == {x.name for x in entries.values() if x.kind == "transcript"},
            "Transcript manifest is incomplete",
        )
    return paths


def inventory_bytes(root):
    """Reconstruct the content-free TSV from the supplied local bundle for auditing."""
    output = io.StringIO(newline="")
    writer = csv.writer(output, delimiter="\t", lineterminator="\n")
    writer.writerow(HEADER)
    files = {key: root / path for key, path in FIXED.items()}
    for kind, pattern in (
        ("pdf", "original-pdfs/*.pdf"),
        ("webp", "images/*.webp"),
        ("svg", "ocr/ocr-diagrams/*.svg"),
    ):
        for path in root.glob(pattern):
            asset = Asset(f"{kind}:{path.stem}", 0, "")
            require(root / asset.relative({}) == path, "Unexpected source filename")
            files[asset.key] = path
    for pid, path in transcript_paths(files["ocr:manifest"], None).items():
        files["transcript:" + pid] = root / path
    for key in sorted(files):
        path = files[key]
        writer.writerow((key, path.stat().st_size, digest(path), "blocked"))
    return output.getvalue().encode("ascii")


def registry():
    raw = REGISTRY.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == REGISTRY_SHA256, "Unrecognized source inventory")
    reader = csv.reader(io.StringIO(raw.decode("ascii")), delimiter="\t")
    require(tuple(next(reader)) == HEADER, "Inventory header mismatch")
    entries = {}
    for key, size, sha, rights in reader:
        require(
            key not in entries and size.isdigit() and DIGEST.fullmatch(sha) and rights == "blocked",
            "Invalid inventory record",
        )
        item = Asset(key, int(size), sha)
        if item.kind == "transcript":
            require(PAGE.fullmatch(item.name), "Invalid transcript ID")
        else:
            item.relative({})
        if item.kind == "pdf":
            require(sha == item.name, "Source PDF ID differs from digest")
        entries[key] = item
    require(
        Counter(x.kind for x in entries.values()) == EXPECTED and FIXED.keys() <= entries.keys(),
        "Inventory coverage mismatch",
    )
    return entries


def _rows(filename):
    with (ROOT / CATALOG_REL[filename]).open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src, delimiter="," if filename.endswith(".csv") else "\t"))


def catalog_check(entries):
    """Verify source occurrences, canonical rows, page coordinates and family totals."""
    pdfs = {x.name for x in entries.values() if x.kind == "pdf"}
    webp = {x.name: x.sha for x in entries.values() if x.kind == "webp"}
    transcripts = {x.name for x in entries.values() if x.kind == "transcript"}
    segments, documents, pages, families = map(_rows, CATALOG)
    source_ids = set()
    inserts = set()
    for segment in segments:
        doc = segment["source_sha256"]
        first, last = int(segment["page_start"]), int(segment["page_end"])
        require(doc in pdfs and 1 <= first <= last <= 9999, "Invalid segment coordinates")
        if segment["segment_role"] == "insert":
            require(first == last, "Expected a single-page insert")
            inserts.add(f"{doc}_p{first:04d}")
        source_ids.update(f"{doc}_p{page:04d}" for page in range(first, last + 1))
    require(
        source_ids == set(webp) == transcripts and pdfs == {pid[:64] for pid in source_ids},
        "Source PDFs, segments, images and transcripts disagree",
    )
    require(len(segments) == 342 and len(set(webp.values())) == 2392, "Unexpected source layout")
    docs = {x["doc_id"]: x for x in documents}
    require(len(docs) == len(documents) == 230 and len(pages) == 2415, "Target catalog count mismatch")
    expected = {}
    counts = Counter()
    family_pages = Counter()
    for doc, row in docs.items():
        first, last = int(row["source_page_start"]), int(row["source_page_end"])
        require(
            DIGEST.fullmatch(doc)
            and row["source_sha256"] in pdfs
            and 1 <= first <= last <= 9999
            and last - first + 1 == int(row["page_count"]),
            "Invalid canonical document coordinates",
        )
        counts[row["family_id"]] += 1
        family_pages[row["family_id"]] += int(row["page_count"])
        for n, original in enumerate(range(first, last + 1), 1):
            expected[f"{doc}_p{n:04d}"] = (doc, n, row["source_sha256"], original)
    image_hashes = set()
    for page in pages:
        doc, n, source, original = expected.pop(page["page_id"])
        pid = f"{source}_p{original:04d}"
        # A sidebar shares all its input bytes with the main work on the page.
        alias = pid
        if docs[doc]["doc_role"] == "part" and docs[doc]["page_count"] == "1" and pid in inserts:
            inserts.remove(pid)
            alias += "#insert"
        require(
            page["doc_id"] == doc
            and int(page["page_num"]) == n
            and page["source_sha256"] == source
            and int(page["source_page_num"]) == original
            and page["source_page_id"] == alias
            and page["image_relpath"] == f"data/images/{pid}.webp"
            and page["image_sha256"] == webp[pid],
            "Incorrect canonical page or image mapping",
        )
        image_hashes.add(webp[pid])
    require(
        not inserts and not expected and image_hashes == set(webp.values()), "Incomplete image coverage"
    )
    require(
        len(families) == len(counts) == 40 and {f["family_id"] for f in families} == set(counts),
        "Family coverage mismatch",
    )
    for row in families:
        key = row["family_id"]
        require(
            counts[key] == int(row["doc_count"]) and family_pages[key] == int(row["page_count"]),
            "Family counts disagree",
        )
    return {
        "source_files": len(entries),
        "source_bytes": sum(x.size for x in entries.values()),
        "source_counts": dict(Counter(x.kind for x in entries.values())),
        "unique_webp": len(image_hashes),
        "empty_transcripts": sum(x.kind == "transcript" and x.size == 0 for x in entries.values()),
        "segments": len(segments),
        "target_documents": len(docs),
        "target_documents_blocked": len(docs),
        "target_pages": len(pages),
        "families": len(families),
    }


@contextmanager
def local_file(path, *, private=False):
    """Do not follow file symlinks or block when an input is a pipe."""
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode), "Expected a regular file")
        if private:
            require(
                info.st_uid == os.getuid() and info.st_mode & 0o077 == 0,
                "Use a private map owned by the operator with mode 0600",
            )
        yield stream


def parse_https(location):
    require(
        location.isascii()
        and all(32 < ord(c) < 127 for c in location)
        and "\\" not in location
        and "#" not in location,
        "Invalid HTTPS address",
    )
    u = urlsplit(location)
    require(
        u.scheme == "https"
        and u.hostname
        and u.username is None
        and u.password is None
        and u.port != 0
        and re.fullmatch(r"[a-z0-9.-]+", u.hostname),
        "Only explicit HTTPS addresses without user information are accepted",
    )
    return u


def public_address(host, port):
    # Reject mixed public/private answers. Pin the selected address for the
    # actual connection, retaining the original hostname for TLS and Host.
    answers = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    require(answers, "No IP address for HTTPS source")
    for result in answers:
        ip = ipaddress.ip_address(result[4][0])
        require(
            ip.is_global
            and not ip.is_multicast
            and not ip.is_reserved
            and not (ip.version == 6 and (ip.ipv4_mapped or ip.sixtofour or ip.teredo)),
            "Only global unicast HTTPS sources are allowed",
        )
    return answers[0][4][0]


class _PinnedHTTPS(http.client.HTTPSConnection):
    def connect(self):
        ip = public_address(self.host, self.port)
        raw = socket.create_connection((ip, self.port), timeout=self.timeout)
        try:
            self.sock = self._context.wrap_socket(raw, server_hostname=self.host)
        except BaseException:
            raw.close()
            raise


@contextmanager
def https_file(location, size):
    parsed = parse_https(location)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.load_default_certs()
    connection = _PinnedHTTPS(parsed.hostname, parsed.port or 443, timeout=30, context=context)
    target = parsed.path or "/"
    if parsed.query:
        target += "?" + parsed.query
    try:
        connection.request("GET", target, headers={"Accept-Encoding": "identity", "Connection": "close"})
        with connection.getresponse() as response:
            require(response.status == 200, "HTTPS source refused, unavailable, partial or redirected")
            require(
                response.getheader("Content-Encoding", "identity").lower() == "identity",
                "Unexpected HTTP encoding",
            )
            declared = response.getheader("Content-Length")
            require(declared is None or declared == str(size), "Unexpected HTTP content length")
            yield response
    finally:
        connection.close()


def read_map(path, entries):
    """Read operator-only locations. Never persist URLs, paths or query strings."""
    locations = {}
    with local_file(path, private=True) as raw:
        reader = csv.reader(
            io.TextIOWrapper(raw, encoding="utf-8", newline=""), delimiter="\t", strict=True
        )
        require(next(reader, None) == ["asset_id", "location"], "Invalid private map header")
        for record in reader:
            require(len(record) == 2, "Invalid private map row")
            key, location = record
            require(
                key in entries
                and key not in locations
                and location
                and location.strip() == location
                and not any(ord(c) < 32 for c in location),
                "Unknown, repeated or malformed map entry",
            )
            if re.match(r"[a-zA-Z][a-zA-Z0-9+.-]*:", location):
                parse_https(location)
                locations[key] = location
            else:
                require(
                    ".." not in Path(location).parts, "Use an absolute local path or a path below the map"
                )
                locations[key] = path.parent / location
    return locations


def _process(stream, item, target=None):
    """Enforce the byte limit even when an HTTPS response has no length header."""
    remain = item.size
    digest = hashlib.sha256()
    started = time.monotonic()
    while True:
        require(time.monotonic() - started < 300, "Per-file read deadline exceeded")
        piece = stream.read(min(CHUNK, remain + 1))
        if not piece:
            break
        require(len(piece) <= remain, "Asset exceeds its registered size")
        remain -= len(piece)
        digest.update(piece)
        if target is not None:
            target.write(piece)
    require(remain == 0 and digest.hexdigest() == item.sha, "Asset size or SHA-256 mismatch")


def _layout(root, entries):
    # Check the transcript manifest before decoding its directory mapping.
    manifest = entries["ocr:manifest"]
    yield manifest, manifest.relative({})
    paths = transcript_paths(root / FIXED[manifest.key], entries)
    for item in entries.values():
        if item.key != manifest.key:
            yield item, item.relative(paths)


def _member(root, relative):
    require(
        not any((root / parent).is_symlink() for parent in relative.parents),
        "Symlink below the selected input root",
    )
    return root / relative


def _strict_tree(root, paths):
    dirs = {p for rel in paths for p in rel.parents}

    def error(_):
        raise CheckError("Cannot read the input directory tree")

    actual = set()
    for current, subdirs, files in os.walk(root, onerror=error):
        rel = Path(current).relative_to(root)
        for folder in subdirs:
            require(
                rel / folder in dirs and not (root / rel / folder).is_symlink(),
                "Unexpected input directory or symlink",
            )
        actual.update(rel / f for f in files)
    require(actual == paths, "Unexpected or missing input files")


def _indexes(root, entries):
    remaining = {x.name for x in entries.values() if x.kind == "webp"}
    for kind in ("ocr:index", "ocr:gzip"):
        ids = remaining.copy()
        file = root / FIXED[kind]
        with gzip.open(file, "rb") if kind == "ocr:gzip" else file.open("rb") as source:
            for line in source:
                row = json.loads(line)
                if kind == "ocr:gzip":
                    pid, doc, n = row["pageId"], row["document"]["key"], row["pageNumber"]
                else:
                    pid, doc, n = row["id"], row["doc"], row["page"]
                require(pid in ids and pid == f"{doc}_p{n:04d}", "Duplicate or unrelated OCR index page")
                ids.remove(pid)
        require(not ids, "Missing OCR index page")


@contextmanager
def _asset_error(item):
    try:
        yield
    except (CheckError, OSError, http.client.HTTPException, ValueError) as error:
        # Keep the frozen asset key for repair, never operator paths or URLs.
        detail = str(error) if isinstance(error, CheckError) else type(error).__name__
        raise CheckError(f"{item.key} ({detail})") from None


def verify(root, entries):
    """Validate all files, including repeated image bytes and empty transcripts."""
    root = root.resolve(strict=True)
    require(root.is_dir(), "Missing input root")
    paths = set()
    for item, relative in _layout(root, entries):
        require(relative not in paths, "Duplicate input path")
        paths.add(relative)
        with _asset_error(item), local_file(_member(root, relative)) as stream:
            _process(stream, item)
    _strict_tree(root, paths)
    _indexes(root, entries)
    return len(paths)


def restore(dest, entries, local=None, locations=None):
    """Create only a fresh directory, including non-executable auxiliary files."""
    locations = locations or {}
    require(
        local is not None or locations.keys() == entries.keys(), "Missing source for one or more assets"
    )
    require(locations.keys() <= entries.keys(), "Unknown map entry")
    require(dest.name not in ("", ".", ".."), "Invalid destination")
    dest = dest.parent.resolve(strict=True) / dest.name
    require(not dest.is_symlink() and not dest.exists(), "Destination already exists")
    require(not dest.is_relative_to(ROOT / ".git"), "A Git directory cannot store recovered input")
    protected = ROOT / "data"
    if protected.exists() or protected.is_symlink():
        require(not dest.is_relative_to(protected.resolve()), "The immutable input directory is protected")
    if local is not None:
        local = local.resolve(strict=True)
        require(
            local.is_dir() and not dest.is_relative_to(local), "Destination overlaps the source directory"
        )
    # Exclusive directory creation also prevents replacing an existing empty directory.
    dest.mkdir(mode=0o700)
    try:
        marker = dest / ".incomplete"
        marker.touch(mode=0o600, exist_ok=False)
        methods = Counter()
        for item, relative in _layout(dest, entries):
            with _asset_error(item):
                location = locations.get(item.key)
                if location is None:
                    location = _member(local, relative)
                remote = isinstance(location, str)
                source = https_file(location, item.size) if remote else local_file(location)
                path = dest / relative
                for parent in reversed(relative.parents):
                    (dest / parent).mkdir(mode=0o700, exist_ok=True)
                with (
                    source as stream,
                    os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as target,
                ):
                    _process(stream, item, target)
                methods["https" if remote else "local"] += 1
        marker.unlink()
        count = verify(dest, entries)
        return {"recovered_by": dict(methods), "verified": count}
    except BaseException:
        shutil.rmtree(dest)
        raise


def _write(path, payload):
    with path.open("x", encoding="utf-8") as out:
        json.dump(payload, out, sort_keys=True, indent=2)
        out.write("\n")


def _now():
    return datetime.now(UTC).isoformat(timespec="seconds")


def _run(args):
    started = time.monotonic()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    folder = ROOT / "runs" / f"sources-{stamp}-{secrets.token_hex(5)}"
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True, check=False
    )
    inputs = [Path(__file__).resolve(), REGISTRY, *(ROOT / CATALOG_REL[k] for k in CATALOG)]
    meta = {
        "version": "sources-1",
        "run_id": folder.name,
        "operation": args.action,
        "started": _now(),
        "commit": commit.stdout.strip() if commit.returncode == 0 else None,
        "system": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "model": None,
        "seed": None,
        "abort": None,
        "inputs_sha256": {},
    }
    try:
        for path in inputs:
            meta["inputs_sha256"][path.relative_to(ROOT).as_posix()] = digest(path)
        _write(folder / "start.json", meta)
        entries = registry()
        summary = catalog_check(entries)
        if args.action == "verify":
            summary["verified"] = verify(args.root, entries)
        if args.action == "restore":
            locations = read_map(args.map, entries) if args.map else {}
            summary.update(restore(args.dest, entries, args.local, locations))
        _write(folder / "checks.json", summary)
        print(json.dumps({"run": folder.name, "operation": args.action, **summary}, sort_keys=True))
    except BaseException as e:  # noqa: BLE001 - prevent disclosure of private locations at the CLI boundary
        meta["abort"] = type(e).__name__
        # Do not interpolate any exception text from the file or network stack.
        if isinstance(e, CheckError):
            meta["error"] = str(e)
        print(f"{folder.name} failed: {meta.get('error', meta['abort'])}", file=sys.stderr)
        return 1
    finally:
        meta.update(
            finished=_now(),
            seconds=time.monotonic() - started,
            outputs_sha256={p.name: digest(p) for p in folder.iterdir() if p.is_file()},
        )
        _write(folder / "manifest.json", meta)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("check", help="verify the public inventory and source-to-catalog mapping")
    verify_cmd = commands.add_parser("verify", help="verify an existing local input tree")
    verify_cmd.add_argument("--root", type=Path, default=ROOT / "data")
    restore_cmd = commands.add_parser("restore", help="copy the original bundle to a new private directory")
    restore_cmd.add_argument("--dest", required=True, type=Path)
    restore_cmd.add_argument(
        "--local", type=Path, help="authorized input tree, possibly incomplete with --map"
    )
    restore_cmd.add_argument("--map", type=Path, help="private TSV with asset_id and location columns")
    args = parser.parse_args()
    if args.action == "restore" and args.local is None and args.map is None:
        parser.error("restore requires --local or --map")
    os.umask(0o077)
    return _run(args)


if __name__ == "__main__":
    sys.exit(main())
