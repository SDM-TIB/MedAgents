"""Phase 1: one model session per unique page image reconciles the PDF and three OCR readings.

Unaltered study material: merge.txt and schema-example.txt (the instruction), the page data
block built by page_prompt, the turn protocol in edit, and blocks.reconcile, which executes
the returned edit program. Wrapper and transport: everything else in this file. The study
ran these prompts with the model named in client.py; here `send` is any callable that takes
(prompt, images) and returns (text, usage).

One deliberate difference from the study wrapper. The instruction offers a "bash" tool.
This runner executes nothing a model writes. "crop" is rendered in process with the same
PyMuPDF calls. "bash" is answered by reader(), a fixed read-only view of the workspace
records. An integrator who has an isolated sandbox can pass it as `shell`.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shlex
import shutil
import sqlite3
import tempfile
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path

import pymupdf as pdf
from PIL import Image

from .blocks import CHANNELS, FIGURE, blocks, compact, pixels, reconcile
from .client import TransportError
from .inputs import read_only, sha, words
from .layout import export_page
from .portable_utils import (
    HERE,
    KEY,
    asset,
    atomic,
    check,
    check_db,
    digest,
    encoded,
    load,
    now,
    obj,
    page_row,
    prior,
    receipt,
    rectangular,
    registry,
    rendered,
    run,
    specification,
    write,
)

INSTRUCTION = (HERE / "merge.txt").read_text(encoding="utf-8")
SCHEMA = (HERE / "schema-example.txt").read_text(encoding="utf-8")
FIELDS = {"base", "order", "changes", "section_path", "printed_page", "figures", "blank", "uncertainties"}
PROGRAMS = (
    "merge.txt",
    "schema-example.txt",
    "merge.py",
    "blocks.py",
    "otsl.py",
    "layout.py",
    "portable_utils.py",
    "models.json",
)
EDITION = "portable-merge-1.1"
READABLE = ("words.json", "blocks.json", "chandra.json", "miner.json", "paddle.json")
PRODUCER = "CardioCite-P1-split_dedup-1.0.0"
LINK = re.compile(r"!\[[^\]\n]*\]\([^)\n]+\)")
REFUSAL = (
    "This runner does not execute commands. Available requests: "
    '{"tool":"crop","box":[left,top,right,bottom]} for page.pdf, and the bash forms '
    "cat FILE, head -c N FILE, tail -c N FILE, tail -c +N FILE, wc -c FILE "
    "for FILE in " + ", ".join(READABLE) + ".\n"
)


@contextmanager
def exclusive(work: Path):
    """One controller per workspace. A crash releases the lock."""
    with (work / ".lock").open("a") as f:
        if os.name == "posix":
            import fcntl

            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("another stage is running in this workspace") from None
        yield


# --- source packets ------------------------------------------------------------------


def _single(payload, row, native):
    with pdf.open(stream=payload, filetype="pdf") as out:
        return len(out) == 1 and rendered(out[0]) == row["rendered_sha256"] and words(out[0]) == native


def _prune(original, index):
    """Preserve inherited resources on pages whose display changes under object rewriting."""
    with pdf.open(original) as doc:
        current = doc[index].xref
        root = doc.pdf_catalog()
        top = int(doc.xref_get_key(root, "Pages")[1].split()[0])
        for k in doc.xref_get_keys(root):
            if k not in ("Type", "Pages", "OCProperties", "OutputIntents", "Version"):
                doc.xref_set_key(root, k, "null")
        seen = set()
        while current != top:
            check(current not in seen, "cyclic page tree")
            seen.add(current)
            parent = int(doc.xref_get_key(current, "Parent")[1].split()[0])
            doc.xref_set_key(parent, "Kids", f"[{current} 0 R]")
            doc.xref_set_key(parent, "Count", "1")
            current = parent
        result = doc.tobytes(garbage=1, clean=False, no_new_id=True)
    with pdf.open(stream=result, filetype="pdf") as out:
        check(
            sum(out.xref_get_key(n, "Type")[1] == "/Page" for n in range(1, out.xref_length())) == 1,
            "unreachable extra page",
        )
    return result


def one_page(original: Path, doc, index, row, native):
    """A one-page PDF that renders and extracts exactly like the page in its document."""
    with pdf.open() as one:
        one.insert_pdf(doc, from_page=index, to_page=index, links=False, annots=True)
        payload = one.tobytes(garbage=3, clean=False, no_new_id=True)
    if _single(payload, row, native):
        return payload, "insert_pdf"
    with pdf.open(original) as copy:
        copy.select([index])
        copy.set_metadata(
            {**(copy.metadata or {}), "creationDate": "", "modDate": "", "producer": PRODUCER}
        )
        payload = copy.tobytes(garbage=4, deflate=True, clean=False, no_new_id=True)
    if _single(payload, row, native):
        return payload, "select"
    payload = _prune(original, index)
    check(_single(payload, row, native), "one-page PDF differs from source " + row["image_sha256"])
    return payload, "prune_tree"


def _catalog(work):
    with read_only(work / "catalog.sqlite") as db:
        return [
            dict(r)
            for r in db.execute(
                """SELECT p.page_id,p.doc_id,p.page_num,p.printed_page,p.image_sha256,p.rendered_sha256,
                          p.width_px,p.height_px,p.image_relpath,d.pdf_relpath,d.family_id
                     FROM pages p JOIN documents d USING(doc_id) ORDER BY p.page_id"""
            )
        ]


def _unique(placements):
    """Pages with identical image bytes are edited once. Conflicting catalog rows are an error."""
    unique = {}
    for r in placements:
        key = r["image_sha256"]
        check(bool(KEY.fullmatch(key)) and r["image_relpath"] == f"images/{key}.webp", "image identifier")
        first = unique.setdefault(key, r)
        check(
            all(first[f] == r[f] for f in ("rendered_sha256", "width_px", "height_px")),
            "one image digest with different renderings " + key,
        )
    return unique


def packets(work: Path) -> Path:
    """Bind a one-page PDF, native words, the page image and three OCR records per unique image."""
    work = Path(work).resolve(strict=True)
    target = work / "packets"
    if target.exists():
        inventory(work)
        return target / "inventory.json"
    placements = _catalog(work)
    unique = _unique(placements)
    by_doc = defaultdict(list)
    for r in placements:
        by_doc[r["doc_id"]].append(r)
    rows, native_digest = {}, {}
    with tempfile.TemporaryDirectory(dir=work, prefix=".packets-") as name:
        stage = Path(name)
        for doc_id, members in sorted(by_doc.items()):
            original = asset(work, members[0]["pdf_relpath"])
            check(sha(original) == doc_id, "document digest " + doc_id)
            with pdf.open(original) as doc:
                check(len(doc) == len(members), "document page count " + doc_id)
                for r in members:
                    key = r["image_sha256"]
                    page = doc[r["page_num"] - 1]
                    native = words(page)
                    native_digest[r["page_id"]] = digest(native)
                    if unique[key] is not r:
                        continue
                    check(sha(asset(work, r["image_relpath"])) == key, "page image " + key)
                    check(rendered(page) == r["rendered_sha256"], "page no longer renders as cataloged")
                    payload, method = one_page(original, doc, r["page_num"] - 1, r, native)
                    dest = stage / key
                    dest.mkdir()
                    (dest / "page.pdf").write_bytes(payload)
                    write(dest / "words.json", native)
                    ocr = {}
                    for channel in CHANNELS.values():
                        record = work / "ocr" / channel / (key + ".json")
                        check(record.is_file(), f"run the {channel} OCR stage first")
                        ocr[channel] = sha(record)
                    rows[key] = {
                        **{k: r[k] for k in ("page_id", "doc_id", "page_num", "image_sha256")},
                        **{k: r[k] for k in ("rendered_sha256", "width_px", "height_px", "image_relpath")},
                        "inputs": ocr,
                        "page_pdf_sha256": sha(dest / "page.pdf"),
                        "words_sha256": sha(dest / "words.json"),
                        "word_count": len(native),
                        "rotation": page.rotation,
                        "method": method,
                        "bad_encoding_words": sum(
                            any(c == "\ufffd" or 0xE000 <= ord(c) <= 0xF8FF for c in w[4]) for w in native
                        ),
                    }
        for r in placements:
            row = rows[r["image_sha256"]]
            row.setdefault("placements", []).append(r["page_id"])
            # Identical pixels can carry a different text layer. The first placement is edited.
            if native_digest[r["page_id"]] != native_digest[row["page_id"]]:
                row.setdefault("other_text_layer", []).append(r["page_id"])
        catalog = sorted(rows.values(), key=lambda r: r["page_id"])
        write(stage / "inventory.json", catalog)
        write(
            stage / "source.json",
            {
                "catalog_sha256": sha(work / "catalog.sqlite"),
                "models_sha256": sha(HERE / "models.json"),
                "pymupdf": pdf.VersionBind,
                "images": len(catalog),
                "placements": len(placements),
                "method": dict(Counter(r["method"] for r in catalog)),
                "created": now(),
            },
        )
        stage.rename(target)
    return target / "inventory.json"


def inventory(work: Path):
    """The packet inventory, after checking that it still describes this catalog."""
    base = work / "packets"
    check((base / "inventory.json").is_file(), "run the packets stage first")
    source = load(base / "source.json")
    check(source["catalog_sha256"] == sha(work / "catalog.sqlite"), "catalog changed after packets")
    check(source["models_sha256"] == sha(HERE / "models.json"), "OCR model pins changed after packets")
    rows = load(base / "inventory.json")
    unique = _unique(_catalog(work))
    check(
        len(rows) == len(unique)
        and all(
            r["image_sha256"] in unique and unique[r["image_sha256"]]["page_id"] == r["page_id"]
            for r in rows
        ),
        "inventory does not match the catalog",
    )
    return rows


# --- one page session ----------------------------------------------------------------


def packed(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def page_prompt(native, choices) -> str:
    """The first-turn prompt: instruction, schema excerpt and the evidence of this page.

    native is the full words.json list, choices the indexed OCR blocks from blocks.blocks().
    """
    compact_words = [[*(round(a) for a in w[:4]), w[4]] for w in native]
    prompt = INSTRUCTION + "\n\n" + SCHEMA
    prompt += (
        "\n\n[PAGE DATA]\nImage 1 = page.webp. The original page.pdf is available in your tool workspace."
    )
    prompt += (
        "\nPDF words with positions (full precision and line/block indices in words.json):\n"
        + packed(compact_words)
    )
    prompt += (
        "\nOCR alternatives (complete original records also available in the tool workspace):\n"
        + packed(compact(choices))
    )
    prompt += "\n[END PAGE DATA]\nReturn the eight-field program or request a tool."
    return prompt


def bindings(row, work):
    key = row["image_sha256"]
    source = work / "packets" / key
    return {
        "page.pdf": (source / "page.pdf", row["page_pdf_sha256"]),
        "words.json": (source / "words.json", row["words_sha256"]),
        "page.webp": (work / row["image_relpath"], key),
        **{name + ".json": (work / "ocr" / name / (key + ".json"), h) for name, h in row["inputs"].items()},
    }


def workspace(row, work, ws):
    """Copy the verified inputs of one page and build its prompt."""
    for name, (file, expected) in bindings(row, work).items():
        dest = ws / name
        shutil.copyfile(file, dest)
        check(sha(dest) == expected, "input digest " + name)
    rows = {name: load(ws / (name + ".json")) for name in row["inputs"]}
    with Image.open(ws / "page.webp") as img:
        size = img.size
    check(size == (int(row["width_px"]), int(row["height_px"])), "page dimensions")
    pins = load(HERE / "models.json")
    check(
        set(rows) == set(CHANNELS.values())
        and all(
            v["image_sha256"] == row["image_sha256"]
            and tuple(v["size"]) == size
            and v["model"] == n
            and v.get("revision") == pins[n][1]
            for n, v in rows.items()
        ),
        "input OCR identity",
    )
    choices, warnings = blocks(rows, size)
    write(ws / "blocks.json", choices)
    native = load(ws / "words.json")
    check(len(native) == row["word_count"], "native words")
    return size, choices, warnings, page_prompt(native, choices)


def _clip(text, limit=12000):
    if len(text) > limit:
        half = limit // 2
        text = text[:half] + f"\n... [{len(text) - 2 * half} characters omitted] ...\n" + text[-half:]
    return text


def reader(command, ws):
    """Answer a fixed set of read-only requests in Python. Nothing is executed."""
    try:
        args = shlex.split(command)
    except ValueError:
        args = []
    name = args[-1].removeprefix("./") if args else ""
    if name not in READABLE:
        return 126, REFUSAL
    data = (ws / name).read_bytes()
    head = args[:-1]
    if head == ["cat"]:
        part = data
    elif head == ["wc", "-c"]:
        part = f"{len(data)} {name}\n".encode()
    elif (
        len(head) == 3
        and head[:2] in (["head", "-c"], ["tail", "-c"])
        and re.fullmatch(r"\+?\d{1,9}", head[2])
    ):
        n = int(head[2])
        if head[0] == "head" and not head[2].startswith("+"):
            part = data[:n]
        elif head[0] == "tail":
            part = (
                data[max(0, n - 1) :] if head[2].startswith("+") else data[len(data) - min(n, len(data)) :]
            )
        else:
            return 126, REFUSAL
    else:
        return 126, REFUSAL
    return 0, part.decode("utf-8", "replace")


def render_detail(document, box, target):
    """The study's crop script, run in process: a region of page.pdf at up to 12x."""
    with pdf.open(document) as doc:
        p = doc[0]
        x, y, r, b = box
        w, h = p.rect.width, p.rect.height
        clip = pdf.Rect(w * x / 1000, h * y / 1000, w * r / 1000, h * b / 1000)
        z = min(12, 2080 / max(clip.width, clip.height))
        p.get_pixmap(matrix=pdf.Matrix(z, z), clip=clip, colorspace=pdf.csRGB, alpha=False).save(
            str(target)
        )


def auxiliary(request, ws, folder, step, shell=None):
    mode = request["tool"]
    with tempfile.TemporaryDirectory(dir=ws.parent, prefix="detail-") as t:
        # A disposable copy keeps every later turn on the original inputs.
        for name in ("page.pdf", "page.webp", *READABLE):
            shutil.copyfile(ws / name, Path(t) / name)
        view = Path(t) / "view.png"
        if mode == "crop":
            pixels(request["box"], (3000, 3000))
            try:
                render_detail(Path(t) / "page.pdf", request["box"], view)
                code, output = 0, ""
            except (RuntimeError, ValueError, ZeroDivisionError) as exc:
                code, output = 1, type(exc).__name__ + "\n"
        else:
            check(mode == "bash" and isinstance(request["command"], str), "tool")
            if shell is None:
                code, output = reader(request["command"], Path(t))
            else:
                code, output = shell(request["command"], Path(t))
        note = f"Tool exit {code}. Output:\n" + _clip(str(output))
        target = None
        if view.is_file() and not view.is_symlink() and view.stat().st_size <= 24000000:
            with Image.open(view) as im:
                check(im.width * im.height < 18000000, "large display")
                pic = im.convert("RGB")
                pic.thumbnail((2160, 2160))
                target = folder / f"detail-{step}.png"
                pic.save(target)
    return note, target


def exchange(folder, turn, prompt, images, send, identity):
    """One recorded request and answer. Used by both phases."""
    write(
        folder / f"turn-{turn}-request.json",
        {
            "model": identity["id"],
            "effort": identity["effort"],
            "prompt": prompt,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "images": [sha(p) for p in images],
        },
    )
    start, stamp = time.monotonic(), now()
    try:
        answer, usage = send(prompt, list(images))
    except TransportError as exc:
        write(
            folder / f"turn-{turn}-error.json",
            {"start": stamp, "seconds": time.monotonic() - start, "error": str(exc)},
        )
        raise
    check(isinstance(answer, str), "transport returned no text")
    write(
        folder / f"turn-{turn}-response.json",
        {"start": stamp, "seconds": time.monotonic() - start, "text": answer, "usage": usage},
    )
    return answer


def deliver(page, out, key, work, folder):
    """Cut the figure regions from the page image and store the page record."""
    for i, fig in enumerate(out["figures"], 1):
        binary = io.BytesIO()
        page.crop(fig["box"]).save(binary, format="PNG")
        fp = folder / "figures" / f"{key}-{i:03}.png"
        atomic(fp, binary.getvalue())
        fig.update(file=fp.relative_to(work).as_posix(), sha256=sha(fp))
    if out["figures"]:
        refs = "\n".join(f"![Figure {n}]({f['file']})" for n, f in enumerate(out["figures"], 1))
        out["content_md"] = (out["content_md"] + "\n\n" + refs).strip()
    atomic(
        folder / "pages" / (key + ".json"),
        (json.dumps(out, sort_keys=True, ensure_ascii=False) + "\n").encode(),
    )


def edit(row, work, folder, send, identity, shell=None):
    """The complete session for one page: up to ten turns, seven tool calls, two repairs."""
    key = row["image_sha256"]
    item = folder / key
    item.mkdir()
    (work / ".tmp").mkdir(mode=0o700, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work / ".tmp", prefix="page-") as t:
        ws = Path(t) / "ws"
        ws.mkdir()
        size, choices, warnings, prompt = workspace(row, work, ws)
        write(
            item / "runtime.json",
            {
                "model": identity["id"],
                "effort": identity["effort"],
                "page_id": row["page_id"],
                "input_digests": {n: v for n, (_, v) in bindings(row, work).items()},
                "blocks_sha256": sha(ws / "blocks.json"),
            },
        )
        images = [ws / "page.webp"]
        calls = repairs = 0
        for i in range(10):
            final_only = calls >= 7 or repairs >= 1
            q = prompt + ("\nReturn the complete final JSON program now." if final_only else "")
            raw = exchange(item, i, q, images, send, identity)
            try:
                d = obj(raw)
                if d.get("tool") in ("crop", "bash") and not final_only:
                    calls += 1
                    try:
                        note, fp = auxiliary(d, ws, item, i, shell)
                    except (ValueError, TypeError, KeyError, OSError) as exc:
                        note, fp = "Tool failed: " + type(exc).__name__, None
                    if fp:
                        images.append(fp)
                        note += f"\nImage {len(images)} is the requested detail."
                    prompt += (
                        "\n[YOUR TOOL REQUEST]\n" + raw + "\n[TOOL DATA]\n" + note + "\n[END TOOL DATA]\n"
                    )
                    write(
                        item / f"tool-{i}.json",
                        {"request": d, "receipt": note, "image_sha256": sha(fp) if fp else None},
                    )
                    continue
                check(
                    set(d) == FIELDS and isinstance(d["blank"], bool) and isinstance(d["order"], list),
                    "program fields",
                )
                output = reconcile(d, choices, size)
            except (ValueError, TypeError, KeyError, AttributeError) as e:
                if repairs >= 2:
                    raise
                repairs += 1
                prompt += (
                    "\n[YOUR RESPONSE]\n"
                    + raw
                    + "\n[FORMAT ERROR] "
                    + str(e)[:160]
                    + "\nCorrect the JSON program. Keep control of every transcription decision. Return the complete program."
                )
                continue
            write(item / "decision.json", d)
            output.update(
                model=identity["id"],
                effort=identity["effort"],
                run_id=folder.name,
                image_sha256=key,
                inputs=row["inputs"],
                source_ocr_sha256=digest(row["inputs"]),
                raw_sha256=digest(d),
                source_warnings=warnings,
                pdf_sha256=row["page_pdf_sha256"],
                words_sha256=row["words_sha256"],
                word_count=row["word_count"],
                tool_calls=calls,
                repaired=bool(repairs),
                zoom=None,
                updated_at=now(),
            )
            with Image.open(ws / "page.webp") as im:
                deliver(im.convert("RGB"), output, key, work, folder)
            summary = {
                "flags": len(output["flags"]),
                "figures": len(output["figures"]),
                "sha256": sha(folder / "pages" / (key + ".json")),
                "step": i,
                "calls": calls,
                "repairs": repairs,
            }
            write(item / "derived.json", summary)
            return summary
    raise ValueError("incomplete turn")


# --- finite, resumable batches -------------------------------------------------------


def serve(folder, pending, perform, workers, stop, halt):
    """Run perform(key, payload) for each pending item and keep one outcome line per attempt."""
    check(1 <= workers <= 100, "between 1 and 100 workers")
    stop = stop or threading.Event()
    lock = threading.Lock()
    counts = Counter()
    queue = list(reversed(pending))

    def worker(_):
        while not stop.is_set():
            with lock:
                if not queue:
                    return
                key, payload = queue.pop()
            row = {"key": key, "started": now()}
            start = time.monotonic()
            try:
                row.update(perform(key, payload), state="ok")
            except TransportError as exc:
                row.update(state="transport", reason=str(exc)[:120])
                if exc.fatal:
                    stop.set()
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                row.update(state="invalid_output", reason=type(exc).__name__, detail=str(exc)[:120])
            except Exception as exc:  # noqa: BLE001 - stop and seal on unexpected worker errors
                row.update(state="failure", reason=type(exc).__name__)
                stop.set()
            with lock:
                row.update(seconds=time.monotonic() - start, finished=now())
                counts[row["state"]] += 1
                if halt(counts):
                    stop.set()
                print(json.dumps(row, ensure_ascii=False), file=outcomes, flush=True)

    with (folder / "outcomes.jsonl").open("x", encoding="utf-8") as outcomes:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(worker, range(workers)))
    return counts, len(queue), stop.is_set()


def _accepted(folder, sealed, row):
    if row.get("state") != "ok":
        return None
    key = row["key"]
    check(sha(receipt(folder, sealed, f"pages/{key}.json")) == row["sha256"], "changed page record " + key)
    return key


def _parameters(work):
    return {"inventory": sha(work / "packets/inventory.json"), "specification": specification(PROGRAMS)}


def merge(work: Path, send, identity, *, workers=4, limit=None, shell=None, stop=None) -> dict:
    """Edit every outstanding unique page. Accepted pages of earlier runs are never repeated."""
    work = Path(work).resolve(strict=True)
    check(limit is None or limit > 0, "limit")
    with exclusive(work):
        rows = {r["image_sha256"]: r for r in inventory(work)}
        params = _parameters(work)
        root = work / "merge"
        root.mkdir(mode=0o700, exist_ok=True)
        index, seals = prior(root, identity, params, _accepted)
        check(set(index) <= set(rows), "accepted page outside the inventory")
        pending = [(k, rows[k]) for k in sorted(rows) if k not in index][:limit]
        summary = {
            "counts": {},
            "unserved": 0,
            "stop": False,
            "accepted_total": len(index),
            "total": len(rows),
        }
        if not pending:
            return summary
        inputs = {
            "catalog.sqlite": work / "catalog.sqlite",
            "packets/inventory.json": work / "packets/inventory.json",
        }
        details = {**params, "workers": workers, "pending": len(pending), "prior": seals}
        with run(root, "merge", inputs, details, identity, PROGRAMS) as folder:
            counts, unserved, stopped = serve(
                folder,
                pending,
                lambda key, row: {
                    "page_id": row["page_id"],
                    **edit(row, work, folder, send, identity, shell),
                },
                workers,
                stop,
                lambda c: c["transport"] >= 10 or (c["ok"] == 0 and c["invalid_output"] >= 5),
            )
            summary.update(
                counts=dict(counts),
                unserved=unserved,
                stop=stopped,
                accepted_total=len(index) + counts["ok"],
                run=folder.name,
            )
            write(folder / "summary.json", summary)
    return summary


# --- export --------------------------------------------------------------------------


class ExactHeading:
    """Pass through the model's own path. Never infer a section from another page."""

    @staticmethod
    def path(page, draft):
        return list(draft["section_path"]), []


def project(before, index, blocks_, changes):
    """Add editor-authored graphic text at its original slot, preserving each prior block."""
    edits = {e["id"] for e in changes if isinstance(e.get("text"), str)}
    slots = {b["id"]: i for i, b in enumerate(blocks_)}
    refs = {r["index"]: r["slot"] for r in index["placements"]}
    extra, placeholders = {}, []
    for i, b in enumerate(blocks_):
        if b["type"] not in FIGURE or b["id"] not in edits or not b["text"].strip():
            continue
        check(b["edited"], "graphic without program")
        if LINK.fullmatch(b["text"].strip()):
            check(i in refs.values(), "orphan reference")
            placeholders.append(b["id"])
            continue
        extra[i] = {**b, "type": "figure_text", "origin": "editor"}
    if not extra:
        return before, [], placeholders
    layout = before["layout_json"]
    check(not any(b["type"] == "figure_text" for b in layout), "input already projected")
    ordered = []
    for b in layout:
        slot = refs[b["figure_index"]] if "figure_index" in b else slots[b["id"]]
        ordered.append((slot, b))
    check([k for k, _ in ordered] == sorted(k for k, _ in ordered), "parent order")
    ordered.extend(extra.items())
    output = [b for _, b in sorted(ordered, key=lambda x: x[0])]

    def text(seq):
        return "\n\n".join(b["text"] for b in seq if b["text"]).strip()

    stripped = [b for b in output if b["type"] != "figure_text"]
    check(stripped == layout and text(stripped) == before["content_md"], "parent round trip")
    check([b for b in output if b["type"] == "figure_text"] == list(extra.values()), "lost figure text")
    return {**before, "layout_json": output, "content_md": text(output)}, list(extra.values()), placeholders


def replay(row, work, source, identity):
    """Re-derive one accepted page from its recorded answer and current inputs. No model call."""
    key = row["image_sha256"]
    sealed = registry(source)
    name = source.name

    def record(relative):
        return load(receipt(source, sealed, relative))

    output = source / "pages" / (key + ".json")
    data = record(f"pages/{key}.json")
    decision = record(f"{key}/decision.json")
    runtime = record(f"{key}/runtime.json")
    result = record(f"{key}/derived.json")
    check(result["sha256"] == sha(output), "derived bytes")
    check(
        data["raw_sha256"] == digest(decision)
        and data["run_id"] == name
        and data["image_sha256"] == key
        and data["model"] == runtime["model"] == identity["id"]
        and data["effort"] == runtime["effort"] == identity["effort"],
        "decision binding",
    )
    check(
        data["pdf_sha256"] == row["page_pdf_sha256"]
        and data["words_sha256"] == row["words_sha256"]
        and data["word_count"] == row["word_count"],
        "native identity",
    )
    check(runtime["input_digests"] == {n: s for n, (_, s) in bindings(row, work).items()}, "runtime files")
    check(
        row["inputs"] == data["inputs"] and data["source_ocr_sha256"] == digest(row["inputs"]), "OCR hashes"
    )
    (work / ".tmp").mkdir(mode=0o700, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work / ".tmp", prefix="replay-") as t:
        size, choices, alerts, initial = workspace(row, work, Path(t))
        check(
            runtime["blocks_sha256"] == sha(Path(t) / "blocks.json") and data["source_warnings"] == alerts,
            "OCR input blocks",
        )
    calls = Counter()
    images = [key]
    answer = None
    for step in range(result["step"] + 1):
        wire = record(f"{key}/turn-{step}-request.json")
        answer = record(f"{key}/turn-{step}-response.json")
        check(
            wire["model"] == identity["id"]
            and wire["effort"] == identity["effort"]
            and wire["prompt_sha256"] == hashlib.sha256(wire["prompt"].encode()).hexdigest()
            and (wire["prompt"] == initial if step == 0 else wire["prompt"].startswith(initial))
            and wire["images"] == images,
            "submitted page",
        )
        if (source / key / f"tool-{step}.json").exists():
            tool = record(f"{key}/tool-{step}.json")
            check(obj(answer["text"]) == tool["request"], "tool request binding")
            calls[tool["request"]["tool"]] += 1
            if tool["image_sha256"]:
                check(
                    sha(receipt(source, sealed, f"{key}/detail-{step}.png")) == tool["image_sha256"],
                    "tool image",
                )
                images.append(tool["image_sha256"])
    check(
        sum(calls.values()) == data["tool_calls"] == result["calls"] and obj(answer["text"]) == decision,
        "final response binding",
    )
    expected = reconcile(decision, choices, size)
    for field in ("layout_json", "section_path", "printed_page", "flags", "base", "changes"):
        check(expected[field] == data[field], "program replay " + field)
    for part in data["layout_json"]:
        rectangular(part["box"], size)
    links = []
    if data["figures"]:
        with Image.open(work / row["image_relpath"]) as img:
            page = img.convert("RGB")
            for n, fig in enumerate(data["figures"], 1):
                rectangular(fig["box"], size)
                relative = f"figures/{key}-{n:03}.png"
                original = receipt(source, sealed, relative)
                check(
                    fig["file"] == f"merge/{name}/{relative}" and sha(original) == fig["sha256"],
                    "crop hash",
                )
                with Image.open(original) as im:
                    ref = page.crop(fig["box"])
                    check(
                        im.size == ref.size and im.convert("RGB").tobytes() == ref.tobytes(), "crop pixels"
                    )
                links.append(f"![Figure {n}]({fig['file']})")
    check(
        [{t: f[t] for t in ("caption", "box")} for f in data["figures"]] == expected["figures"],
        "graphic instructions",
    )
    check(
        (expected["content_md"] + "\n\n" + "\n".join(links)).strip() == data["content_md"], "rendered text"
    )
    trace = {
        "image_sha256": key,
        "editor_run": name,
        "derived_sha256": sha(output),
        "program_sha256": sha(source / key / "decision.json"),
        "pdf_page": row["page_num"],
        "doc_id": row["doc_id"],
        "word_count": row["word_count"],
        "inputs": runtime["input_digests"],
        "tools": dict(calls),
        "repairs": result["repairs"],
        "uncertainties": decision["uncertainties"],
        "flags": data["flags"],
        "n_figures": len(links),
        "blank": decision["blank"],
    }
    return data, decision, trace


def recorded_identity(root: Path):
    """The single model setting used by all runs of one stage."""
    found = [load(p / "start.json")["models"] for p in sorted(root.glob("*")) if p.is_dir()]
    check(bool(found), "no runs in " + root.name)
    check(all(f == found[0] for f in found), "runs with different model settings")
    return found[0]


def companions(directory: Path):
    """Bind the complete small ledgers as well as the database and row stream."""
    return {
        item.name: sha(item)
        for item in sorted(directory.iterdir())
        if item.name != "publication.json" and item.suffix in {".jsonl", ".json"} and item.is_file()
    }


def publish(stage: Path, target: Path, label: str):
    """Rename a complete staging folder, then expose its database beside the catalog."""
    out = target.parent / label
    if not out.exists():
        stage.rename(out)
    record = load(out / "publication.json")
    check(sha(out / "corpus.sqlite") == record["database_sha256"], "published database changed")
    check(sha(out / "page_ocr.jsonl") == record["jsonl_sha256"], "published row stream changed")
    check(companions(out) == record["ledgers_sha256"], "published ledgers changed")
    if label == "merge-export":
        check(sha(target.parent / "catalog.sqlite") == record["catalog_sha256"], "catalog changed")
    else:
        check(sha(target.parent / "merged.sqlite") == record["parent_sha256"], "parent database changed")
    if not target.exists():
        os.link(out / "corpus.sqlite", target)
    check(sha(target) == record["database_sha256"], f"{target.name} differs from its export record")
    return target


def export(work: Path) -> Path:
    """Verify every accepted page again and write merged.sqlite with its JSONL ledgers."""
    work = Path(work).resolve(strict=True)
    target = work / "merged.sqlite"
    with exclusive(work):
        if (work / "merge-export").exists():
            return publish(work / "merge-export", target, "merge-export")
        check(not target.exists(), "merged.sqlite without an export record")
        rows = {r["image_sha256"]: r for r in inventory(work)}
        root = work / "merge"
        identity = recorded_identity(root)
        index, seals = prior(root, identity, _parameters(work), _accepted)
        check(set(index) == set(rows), f"{len(rows) - len(index)} pages are not merged yet")
        placements = _catalog(work)
        stats, tools, bases = Counter(), Counter(), Counter()
        accepted, family, shared = {}, {}, set()
        with tempfile.TemporaryDirectory(dir=work, prefix=".export-") as name:
            stage = Path(name) / "stage"
            stage.mkdir()
            with (stage / "lineage.jsonl").open("x", encoding="utf-8") as ledger:
                for key in sorted(rows):
                    data, decision, trace = replay(rows[key], work, index[key], identity)
                    accepted[key] = (data, decision)
                    print(encoded(trace), file=ledger)
                    tools.update(trace["tools"])
                    bases[data["base"]] += 1
                    stats.update(
                        images=1,
                        figures=trace["n_figures"],
                        blank=int(trace["blank"]),
                        extra_tools=bool(data["tool_calls"]),
                        with_flags=bool(data["flags"]),
                        with_edits=bool(data["changes"]),
                        declared_uncertain=bool(trace["uncertainties"]),
                        repaired=int(data["repaired"]),
                    )
            draft = stage / "corpus.sqlite"
            shutil.copyfile(work / "catalog.sqlite", draft)
            with (
                closing(sqlite3.connect(draft)) as db,
                (stage / "page_ocr.jsonl").open("x", encoding="utf-8") as records,
                (stage / "placements.jsonl").open("x", encoding="utf-8") as traces,
                (stage / "retained.jsonl").open("x", encoding="utf-8") as retained,
                db,
            ):
                db.execute("PRAGMA foreign_keys=ON")
                check_db(db, 0)
                for page in placements:
                    key = page["image_sha256"]
                    data, decision = accepted[key]
                    data = json.loads(json.dumps(data))  # crop paths are rewritten per placement
                    size = (page["width_px"], page["height_px"])
                    for fig in data["figures"]:
                        old = work / fig["file"]
                        new = work / "figures" / old.name
                        atomic(new, old.read_bytes())
                        check(sha(new) == fig["sha256"], "published crop digest")
                        fig["file"] = "figures/" + old.name
                    first, index_row = export_page(page, data, ExactHeading())
                    check(
                        first["section_path"] == data["section_path"] and not index_row["inherited"],
                        "heading decision",
                    )
                    out, added, refs = project(first, index_row, data["layout_json"], decision["changes"])
                    for part in out["layout_json"]:
                        rectangular(part["box"], size)
                    if family.setdefault(key, page["family_id"]) != page["family_id"]:
                        shared.add(key)
                    db.execute(
                        "INSERT INTO page_ocr VALUES (?,?,?,?,?,?,?,?,?)",
                        (
                            page["page_id"],
                            encoded(out["section_path"]),
                            out["content_md"],
                            encoded(out["layout_json"]),
                            encoded(out["figures"]),
                            EDITION,
                            identity["id"],
                            data["source_ocr_sha256"],
                            data["updated_at"],
                        ),
                    )
                    check(page_row(db, page["page_id"]) == out, "database round trip")
                    print(encoded(out), file=records)
                    index_row.update(
                        parent_sha256=index_row["export_sha256"],
                        export_sha256=digest(out),
                        printed_catalog=page["printed_page"],
                        printed_editor=data["printed_page"],
                        editor_run=data["run_id"],
                        relative_image=page["image_relpath"],
                    )
                    print(encoded(index_row), file=traces)
                    if added or refs:
                        print(
                            encoded(
                                dict(
                                    page_id=page["page_id"],
                                    image_sha256=key,
                                    references=refs,
                                    added=[
                                        dict(id=b["id"], text_digest=digest(b["text"]), box=b["box"])
                                        for b in added
                                    ],
                                )
                            ),
                            file=retained,
                        )
                    stats.update(placements=1, explicit_graphic_text=len(added), graphic_links=len(refs))
                check_db(db, len(placements))
            draft.chmod(0o400)
            write(
                stage / "summary.json",
                {
                    "counts": dict(stats),
                    "base": dict(bases),
                    "tool_calls": dict(tools),
                    # Relevant when families separate development from test material.
                    "images_shared_across_families": sorted(shared),
                },
            )
            write(
                stage / "publication.json",
                {
                    "edition": EDITION,
                    "model": identity,
                    "catalog_sha256": sha(work / "catalog.sqlite"),
                    "database_sha256": sha(draft),
                    "jsonl_sha256": sha(stage / "page_ocr.jsonl"),
                    "ledgers_sha256": companions(stage),
                    "runs": seals,
                    "specification": specification(PROGRAMS),
                    "created": now(),
                },
            )
            return publish(stage, target, "merge-export")
