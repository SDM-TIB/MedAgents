"""Isolated page sessions with a PDF tool and no predetermined source ranking."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from agent.harness.adapters.base import Job
from agent.harness.sandbox import Sandbox
from corpus.native.prepare import AREA, check
from corpus.pipeline.blocks import blocks, compact, pixels, reconcile
from corpus.pipeline.vlm_merge import deliver
from infra.record import ROOT, now, sha, write
from infra.terra import BINARY, invoke
from infra.vision import TransportError, digest, obj

HERE = Path(__file__).parent
MODEL = "gpt-6.3-astra"
EFFORT = "low"
FIELDS = {"base", "order", "changes", "section_path", "printed_page", "figures", "blank", "uncertainties"}
INSTRUCTION = (HERE / "instruction.txt").read_text()
PDF_CROP = """python - <<'PY'
import pymupdf as f
with f.open("page.pdf") as pdf:
    p = pdf[0]
    x,y,r,b = {box}
    w,h = p.rect.width,p.rect.height
    clip = f.Rect(w*x/1000,h*y/1000,w*r/1000,h*b/1000)
    z = min(12, 2080 / max(clip.width, clip.height))
    p.get_pixmap(matrix=f.Matrix(z,z), clip=clip, colorspace=f.csRGB, alpha=False).save("view.png")
PY"""


def packed(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def bindings(r, base):
    key = r["image_sha256"]
    source = base / "packets" / key
    return {
        "page.pdf": (source / "page.pdf", r["page_pdf_sha256"]),
        "words.json": (source / "words.json", r["words_sha256"]),
        "page.webp": (ROOT / r["image_relpath"], key),
        **{
            name + ".json": (ROOT / "build/ocr" / name / (key + ".json"), h)
            for name, h in r["inputs"].items()
        },
    }


def workspace(r, base, ws):
    paths = bindings(r, base)
    for name, (file, expected) in paths.items():
        dest = ws / name
        shutil.copyfile(file, dest)
        check(sha(dest) == expected, "input digest " + name)
    rows = {name: json.loads((ws / (name + ".json")).read_bytes()) for name in r["inputs"]}
    with Image.open(ws / "page.webp") as img:
        size = img.size
    check(size == (int(r["width_px"]), int(r["height_px"])), "page dimensions")
    check(
        set(rows) == {"miner", "paddle", "chandra"}
        and all(
            v["image_sha256"] == r["image_sha256"] and tuple(v["size"]) == size and v["model"] == n
            for n, v in rows.items()
        ),
        "input OCR identity",
    )
    choices, warnings = blocks(rows, size)
    write(ws / "blocks.json", choices)
    full = json.loads((ws / "words.json").read_bytes())
    check(len(full) == r["word_count"], "native words")
    native = [[*(round(a) for a in w[:4]), w[4]] for w in full]
    prompt = INSTRUCTION + "\n\n" + (base / "schema.txt").read_text()
    prompt += (
        "\n\n[PAGE DATA]\nImage 1 = page.webp. The original page.pdf is available in your tool workspace."
    )
    prompt += (
        "\nPDF words with positions (full precision and line/block indices in words.json):\n"
        + packed(native)
    )
    prompt += (
        "\nOCR alternatives (complete original records also available in the tool workspace):\n"
        + packed(compact(choices))
    )
    prompt += "\n[END PAGE DATA]\nReturn the eight-field program or request a tool."
    return size, choices, warnings, prompt


def auxiliary(request, ws, folder, step):
    mode = request["tool"]
    if mode == "crop":
        pixels(request["box"], (3000, 3000))
        command = PDF_CROP.format(box=packed(request["box"]))
    else:
        check(mode == "bash" and isinstance(request["command"], str), "tool")
        command = request["command"]
    # A disposable copy prevents a command from changing the inputs of any subsequent turn.
    with tempfile.TemporaryDirectory(dir=AREA, prefix="detail-") as t:
        for path in ws.iterdir():
            if path.name in {
                "page.pdf",
                "page.webp",
                "words.json",
                "blocks.json",
                "chandra.json",
                "miner.json",
                "paddle.json",
            }:
                shutil.copyfile(path, Path(t) / path.name)
        s = Sandbox(t, ROOT / ".venv", max_file_bytes=1 << 25)
        result = s.run(command, 25, 12000)
        note = f"Tool exit {result.exit_code}. Output:\n" + result.output
        file = s.resolve_inside("view.png")
        target = None
        if file and file.is_file() and not file.is_symlink() and file.stat().st_size <= 24000000:
            with Image.open(file) as im:
                check(im.width * im.height < 18000000, "large display")
                pic = im.convert("RGB")
                pic.thumbnail((2160, 2160))
                target = folder / f"detail-{step}.png"
                pic.save(target)
    return note, target


def submission(ws, folder, i, prompt, images, sender=invoke):
    job = Job(
        prompt,
        [SimpleNamespace(path=str(p)) for p in images],
        ws,
        ws,
        None,
        (),
        [],
        {"name": "astra", "model_id": MODEL, "codex_binary": BINARY, "reasoning_effort": EFFORT},
        {},
    )
    write(
        folder / f"turn-{i}-request.json",
        {
            "model": MODEL,
            "effort": EFFORT,
            "prompt": prompt,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "images": [sha(p) for p in images],
        },
    )
    start = time.monotonic()
    stamp = now()
    try:
        answer, pid, usage = sender(job)
    except TransportError as exc:
        write(
            folder / f"turn-{i}-error.json",
            {"start": stamp, "seconds": time.monotonic() - start, "error": str(exc)},
        )
        raise
    write(
        folder / f"turn-{i}-response.json",
        {"start": stamp, "seconds": time.monotonic() - start, "pid": pid, "text": answer, "usage": usage},
    )
    return answer


def edit(r, base, run, worker, sender=invoke):
    key = r["image_sha256"]
    folder = run / key
    folder.mkdir()
    with tempfile.TemporaryDirectory(dir=AREA, prefix=f"worker-{worker}-") as t:
        ws = Path(t)
        size, choices, warnings, prompt = workspace(r, base, ws)
        write(
            folder / "runtime.json",
            {
                "worker": worker,
                "model": MODEL,
                "effort": EFFORT,
                "page_id": r["page_id"],
                "input_digests": {n: v for n, (_, v) in bindings(r, base).items()},
                "blocks_sha256": sha(ws / "blocks.json"),
            },
        )
        images = [ws / "page.webp"]
        calls = repairs = 0
        for i in range(10):
            final_only = calls >= 7 or repairs >= 1
            q = prompt + ("\nReturn the complete final JSON program now." if final_only else "")
            raw = submission(ws, folder, i, q, images, sender)
            try:
                d = obj(raw)
                if d.get("tool") in ("crop", "bash") and not final_only:
                    calls += 1
                    try:
                        note, fp = auxiliary(d, ws, folder, i)
                    except (ValueError, TypeError, KeyError, OSError) as exc:
                        note, fp = "Tool failed: " + type(exc).__name__, None
                    if fp:
                        images.append(fp)
                        note += f"\nImage {len(images)} is the requested detail."
                    prompt += (
                        "\n[YOUR TOOL REQUEST]\n" + raw + "\n[TOOL DATA]\n" + note + "\n[END TOOL DATA]\n"
                    )
                    write(
                        folder / f"tool-{i}.json",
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
            write(folder / "decision.json", d)
            output.update(
                model=MODEL,
                effort=EFFORT,
                run_id=run.name,
                image_sha256=key,
                inputs=r["inputs"],
                source_ocr_sha256=digest(r["inputs"]),
                raw_sha256=digest(d),
                source_warnings=warnings,
                pdf_sha256=r["page_pdf_sha256"],
                words_sha256=r["words_sha256"],
                word_count=r["word_count"],
                tool_calls=calls,
                repaired=bool(repairs),
                zoom=None,
                updated_at=now(),
            )
            with Image.open(ws / "page.webp") as im:
                deliver(im.convert("RGB"), output, key, destination=run / "pages")
            summary = {
                "flags": len(output["flags"]),
                "figures": len(output["figures"]),
                "sha256": sha(run / "pages" / (key + ".json")),
                "step": i,
                "calls": calls,
                "repairs": repairs,
            }
            write(folder / "derived.json", summary)
            return summary
    raise ValueError("incomplete turn")
