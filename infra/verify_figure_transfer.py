"""Replay the private figure study through an extracted distribution, offline.

Run with a clean interpreter using -I -B. The only transport substitution is
the final HTTP operation. Even the original image payloads must match after
decoding the Chat Completions message. The temporary workspace is private.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import shutil
import sys
import tempfile
import threading
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EDITION = (ROOT / "build/figure-ocr-v1/edition").resolve()
PRODUCTS = ("readings.jsonl", "placements.jsonl", "search.jsonl")


def deny_network(event, _args):
    if event in {"socket.connect", "socket.bind", "socket.getaddrinfo", "socket.sendto"}:
        raise PermissionError("offline replay")


def execute(package, work):
    sys.path.insert(0, str(package))
    sys.path.append(str(ROOT / "infra"))
    from verify_transfer import CAPTION, SOURCES, artifact, local, read, registry, rows, sha, verify
    from corpus.pipeline import client, figure_index, merge
    from corpus.pipeline.portable_utils import write

    verify(
        all(
            Path(m.__file__).resolve().is_relative_to(package)
            for name, m in sys.modules.items()
            if name.startswith("corpus.pipeline.")
        ),
        "module outside archive",
    )
    for line in (package / "manifest.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        file = (package / name).resolve(strict=True)
        verify(file.is_relative_to(package) and sha(file) == digest, "changed package")
    # Place the finalized caption database in the distribution's directory layout.
    # Preserve the study's relative paths and adapt only the publication ledger.
    cap = work / "caption-export"
    cap.mkdir()
    for name in ("lineage.jsonl", "summary.json", "page_ocr.jsonl"):
        shutil.copyfile(artifact(CAPTION, name), cap / name)
    shutil.copyfile(artifact(CAPTION, "corpus.sqlite"), work / "corpus.sqlite")
    record = read(artifact(CAPTION, "publication.json"))
    write(cap / "publication.json", dict(**record, ledgers_sha256=merge.companions(cap)))
    packets = work / "packets"
    packets.mkdir()
    shutil.copyfile(artifact(SOURCES, "inventory.json"), packets / "inventory.json")
    # The original study keeps both names for identical page images. A regular
    # portable import would store them under one digest. Exercise both names here.
    for link, files in figure_index.entries(work / "corpus.sqlite"):
        rel = Path(files["page"])
        verify(not rel.is_absolute() and ".." not in rel.parts, "page path")
        target = work / rel
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / rel, target)
        verify(sha(target) == link["image_sha256"], "page alias mismatch")
    db, items, links = figure_index.inventory(work)
    trace = {row["item"]: row for row in rows(artifact(EDITION, "lineage.jsonl"))}
    verify(set(items) == set(trace), "unmatched reading")
    for k, item in items.items():
        check = trace[k]
        verify(
            check["packet"] == item["packet"] and sorted(check["placements"]) == sorted(item["placements"]),
            "changed spatial metadata",
        )
        for field in ("pdf", "page", "figure"):
            rel = Path(item[field])
            verify(not rel.is_absolute() and ".." not in rel.parts, "input path")
            target = work / rel
            if target.exists():
                continue
            src = artifact(SOURCES, str(rel)) if field == "pdf" else ROOT / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, target)

    models = {
        (registry(local(v["run"]))["models"]["id"], registry(local(v["run"]))["models"]["effort"])
        for v in trace.values()
    }
    verify(len(models) == 1, "model mismatch")
    model, effort = models.pop()
    counts = Counter()
    mutex = threading.Lock()

    def recorded(request, _timeout):
        verify(
            request.get_method() == "POST"
            and request.full_url == "https://recording.invalid/v1/chat/completions"
            and request.get_header("Authorization") is None,
            "transport fields",
        )
        body = json.loads(request.data)
        verify(
            set(body) == {"model", "reasoning_effort", "messages"}
            and body["model"] == model
            and body["reasoning_effort"] == effort,
            "generation arguments",
        )
        (message,) = body["messages"]
        verify(message["role"] == "user" and set(message) == {"role", "content"}, "message format")
        text, *images = message["content"]
        verify(text["type"] == "text", "prompt missing")
        hashes = []
        for i, image in enumerate(images):
            mime, payload = image["image_url"]["url"].split(",", 1)
            verify(
                image["type"] == "image_url"
                and mime == ("data:image/webp;base64" if i == 2 else "data:image/png;base64"),
                "image MIME",
            )
            hashes.append(hashlib.sha256(base64.b64decode(payload, validate=True)).hexdigest())
        key = hashes[0]
        with mutex:
            i = counts[key]
            counts[key] += 1
        entry = trace[key]
        parent = local(entry["run"])
        req = artifact(parent, f"{key}/turn-{i}-request.json")
        resp = artifact(parent, f"{key}/turn-{i}-response.json")
        verify(
            entry["turns"][i] == dict(request_sha256=sha(req), response_sha256=sha(resp), images=hashes),
            "recorded request or response differs",
        )
        verify(
            read(req)
            == dict(
                model=model,
                effort=effort,
                images=hashes,
                prompt=text["text"],
                prompt_sha256=hashlib.sha256(text["text"].encode()).hexdigest(),
            ),
            "study request changed",
        )
        reply = {"choices": [{"message": {"content": read(resp)["text"]}}], "model": model}
        return 200, json.dumps(reply).encode(), {}

    client._post = recorded
    endpoint = client.ChatClient(
        "https://recording.invalid/v1", model, key_env=None, effort=effort, retries=0
    )
    progress = figure_index.read(work, endpoint.send, endpoint.identity(), workers=6)
    verify(progress["accepted_total"] == len(items), "incomplete recording playback")
    verify(dict(counts) == {k: len(v["turns"]) for k, v in trace.items()}, "unused model turns")
    output = figure_index.export(work)
    verify(output == figure_index.export(work), "unstable repeat export")
    digests = {}
    for name in PRODUCTS:
        verify(
            (output / name).read_bytes() == artifact(EDITION, name).read_bytes(), "different export " + name
        )
        digests[name] = sha(output / name)
    summary = read(artifact(EDITION, "summary.json"))
    verify(read(output / "summary.json") == summary, "different aggregate")
    verify(
        sha(db) == sha(artifact(CAPTION, "corpus.sqlite"))
        and sha(cap / "page_ocr.jsonl") == sha(artifact(CAPTION, "page_ocr.jsonl")),
        "source changed",
    )
    return dict(
        passed=True,
        model=model,
        effort=effort,
        crops=len(items),
        placements=len(links),
        messages=counts.total(),
        manifest=sha(package / "manifest.sha256"),
        product_sha256=digests,
        corpus_sha256=sha(db),
        network=False,
        fresh_predictions=0,
    )


if __name__ == "__main__":
    if not sys.flags.isolated or not sys.flags.dont_write_bytecode:
        raise SystemExit("use -I -B with the portable requirements")
    os.umask(0o077)
    sys.addaudithook(deny_network)
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("unpacked", type=Path)
    with tempfile.TemporaryDirectory(dir=ROOT / "build/portable-check", prefix="figure-check-") as tmp:
        print(
            json.dumps(execute(args.parse_args().unpacked.resolve(strict=True), Path(tmp)), sort_keys=True)
        )
