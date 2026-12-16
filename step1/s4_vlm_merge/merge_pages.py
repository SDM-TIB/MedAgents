"""S4 · Step 2 of 2 · Merge every page with the VLM into one edit program.

Input:  build/astra-native-v1/sources (from prepare_packets.py), build/ocr/<reader>/, data/images
Output: runs/<id>-astra-native-*/ with pages/<image_sha256>.json, figures/, one receipt folder per
        page and outcomes.jsonl; linked as build/astra-native-v1/batch-<id>
Run:    python -m step1.s4_vlm_merge.merge_pages [--limit N]

Model and reasoning effort come from step1/models.json (vlm_merge). Each page is one session:

  1. The prompt is prompt.txt, the format example (schema_example.txt), the PDF words with rounded
     positions and the three OCR block lists (C Chandra, M MinerU, P PaddleOCR-VL). Image 1 is the page.
  2. Instead of the final answer the model may request a tool:
       {"tool":"crop","box":[x0,y0,x1,y1]}  renders that region of the original PDF page sharply
       {"tool":"bash","command":"..."}      runs a command on a disposable copy of the page files
                                            (page.pdf, page.webp, words.json, blocks.json, the three
                                            OCR files) in an isolated sandbox without network
     A saved view.png is attached as the next image. The tool request and its output are
     appended to the prompt, and the whole prompt is sent again with all images.
  3. At most 7 tool requests and 2 format repairs. After the 7th tool request, or after the first
     repair, only the final program is accepted.
  4. The final answer is the eight-field edit program
       {base, order, changes, section_path, printed_page, figures, blank, uncertainties}.
     It is applied deterministically to the OCR blocks (s3 lib/blocks.reconcile). Figures are cut
     from the original page pixels. Every request, response, tool call and input digest is stored,
     so step 5 can replay the page without calling the model.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import tempfile
import time
from collections import Counter
from pathlib import Path

from PIL import Image

from core.llm import ChatClient, TransportError, load_step1_models
from core.record import ROOT, now, run, sha, write
from core.vision import digest, obj
from step1.s3_ocr_three_readers.lib.blocks import blocks, compact, pixels, reconcile
from step1.s4_vlm_merge.lib.sandbox import Sandbox
from step1.s4_vlm_merge.prepare_packets import AREA, check

HERE = Path(__file__).resolve().parent
CONFIG = load_step1_models(HERE.parent / "models.json")["vlm_merge"]
MODEL = CONFIG["model"]
EFFORT = CONFIG.get("reasoning_effort")
INSTRUCTION = (HERE / "prompt.txt").read_text()
FIELDS = {"base", "order", "changes", "section_path", "printed_page", "figures", "blank", "uncertainties"}
MAX_TOOL_CALLS = 7
MAX_REPAIRS = 2
MAX_TURNS = 10
TOOL_FILES = {"page.pdf", "page.webp", "words.json", "blocks.json", "chandra.json", "miner.json", "paddle.json"}

# The crop tool renders a PDF region at up to 12x zoom, longest side about 2,080 px.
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

# Files that fix the method. A run refuses to start if one of them differs from this list.
SPECIFICATION = ROOT / "protocols/P1-native-repo.sha256"


def packed(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def bindings(r, base):
    """Every input file of one page with its expected SHA-256."""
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
    """Copy and verify the page inputs, build the OCR blocks and the first prompt."""
    for name, (file, expected) in bindings(r, base).items():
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
    prompt += "\n\n[PAGE DATA]\nImage 1 = page.webp. The original page.pdf is available in your tool workspace."
    prompt += (
        "\nPDF words with positions (full precision and line/block indices in words.json):\n" + packed(native)
    )
    prompt += (
        "\nOCR alternatives (complete original records also available in the tool workspace):\n"
        + packed(compact(choices))
    )
    prompt += "\n[END PAGE DATA]\nReturn the eight-field program or request a tool."
    return size, choices, warnings, prompt


def run_tool(request, ws, folder, step):
    """Run one crop or bash request on a disposable copy of the page files."""
    if request["tool"] == "crop":
        pixels(request["box"], (3000, 3000))
        command = PDF_CROP.format(box=packed(request["box"]))
    else:
        check(request["tool"] == "bash" and isinstance(request["command"], str), "tool")
        command = request["command"]
    with tempfile.TemporaryDirectory(dir=AREA, prefix="detail-") as t:
        for path in ws.iterdir():
            if path.name in TOOL_FILES:
                shutil.copyfile(path, Path(t) / path.name)
        box = Sandbox(t, ROOT / ".venv", max_file_bytes=1 << 25)
        result = box.run(command, 25, 12000)
        note = f"Tool exit {result.exit_code}. Output:\n" + result.output
        file = box.resolve_inside("view.png")
        target = None
        if file and file.is_file() and not file.is_symlink() and file.stat().st_size <= 24000000:
            with Image.open(file) as im:
                check(im.width * im.height < 18000000, "large display")
                pic = im.convert("RGB")
                pic.thumbnail((2160, 2160))
                target = folder / f"detail-{step}.png"
                pic.save(target)
    return note, target


def submit(client, folder, i, prompt, images):
    """Send the full prompt with all images; store request and response as receipts."""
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
    start, stamp = time.monotonic(), now()
    try:
        answer, usage = client.send(prompt, images)
    except TransportError as exc:
        write(folder / f"turn-{i}-error.json", {"start": stamp, "seconds": time.monotonic() - start, "error": str(exc)})
        raise
    write(
        folder / f"turn-{i}-response.json",
        {"start": stamp, "seconds": time.monotonic() - start, "text": answer, "usage": usage},
    )
    return answer


def save_page(page, out, key, run_folder):
    """Cut every figure from the original pixels and write the page record."""
    for i, fig in enumerate(out["figures"], 1):
        binary = io.BytesIO()
        page.crop(fig["box"]).save(binary, format="PNG")
        fp = run_folder / "figures" / f"{key}-{i:03}.png"
        fp.parent.mkdir(exist_ok=True)
        fp.write_bytes(binary.getvalue())
        fig.update(file=str(fp.relative_to(ROOT)), sha256=sha(fp))
    if out["figures"]:
        refs = "\n".join(f"![Figure {n}]({f['file']})" for n, f in enumerate(out["figures"], 1))
        out["content_md"] = (out["content_md"] + "\n\n" + refs).strip()
    target = run_folder / "pages" / (key + ".json")
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(out, sort_keys=True, ensure_ascii=False) + "\n")


def merge_page(client, r, base, run_folder):
    """One page session: tools on request, then the validated edit program."""
    key = r["image_sha256"]
    folder = run_folder / key
    folder.mkdir()
    with tempfile.TemporaryDirectory(dir=AREA, prefix="page-") as t:
        ws = Path(t)
        size, choices, warnings, prompt = workspace(r, base, ws)
        write(
            folder / "runtime.json",
            {
                "model": MODEL,
                "effort": EFFORT,
                "page_id": r["page_id"],
                "input_digests": {n: v for n, (_, v) in bindings(r, base).items()},
                "blocks_sha256": sha(ws / "blocks.json"),
            },
        )
        images = [ws / "page.webp"]
        calls = repairs = 0
        for i in range(MAX_TURNS):
            final_only = calls >= MAX_TOOL_CALLS or repairs >= 1
            q = prompt + ("\nReturn the complete final JSON program now." if final_only else "")
            raw = submit(client, folder, i, q, images)
            try:
                d = obj(raw)
                if d.get("tool") in ("crop", "bash") and not final_only:
                    calls += 1
                    try:
                        note, fp = run_tool(d, ws, folder, i)
                    except (ValueError, TypeError, KeyError, OSError) as exc:
                        note, fp = "Tool failed: " + type(exc).__name__, None
                    if fp:
                        images.append(fp)
                        note += f"\nImage {len(images)} is the requested detail."
                    prompt += "\n[YOUR TOOL REQUEST]\n" + raw + "\n[TOOL DATA]\n" + note + "\n[END TOOL DATA]\n"
                    write(folder / f"tool-{i}.json", {"request": d, "receipt": note, "image_sha256": sha(fp) if fp else None})
                    continue
                check(
                    set(d) == FIELDS and isinstance(d["blank"], bool) and isinstance(d["order"], list),
                    "program fields",
                )
                output = reconcile(d, choices, size)
            except (ValueError, TypeError, KeyError, AttributeError) as e:
                if repairs >= MAX_REPAIRS:
                    raise
                repairs += 1
                prompt += (
                    "\n[YOUR RESPONSE]\n" + raw + "\n[FORMAT ERROR] " + str(e)[:160]
                    + "\nCorrect the JSON program. Keep control of every transcription decision. Return the complete program."
                )
                continue
            write(folder / "decision.json", d)
            output.update(
                model=MODEL,
                effort=EFFORT,
                run_id=run_folder.name,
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
                save_page(im.convert("RGB"), output, key, run_folder)
            summary = {
                "flags": len(output["flags"]),
                "figures": len(output["figures"]),
                "sha256": sha(run_folder / "pages" / (key + ".json")),
                "step": i,
                "calls": calls,
                "repairs": repairs,
            }
            write(folder / "derived.json", summary)
            return summary
    raise ValueError("incomplete turn")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--endpoint", default=None, help="OpenAI-compatible base URL (or LLM_BASE_URL)")
    parser.add_argument("--limit", type=int, default=None, help="Merge at most N pending pages")
    args = parser.parse_args()
    base = (AREA / "sources").resolve(strict=True)
    for line in SPECIFICATION.read_text().splitlines():
        h, f = line.split(maxsplit=1)
        check(sha(ROOT / f) == h, "method file changed: " + f)
    rows = json.loads((base / "inventory.json").read_bytes())
    done = set()
    for batch in sorted(AREA.glob("batch-*")):
        for line in (batch / "outcomes.jsonl").read_text().splitlines():
            item = json.loads(line)
            if item["state"] == "ok":
                done.add(item["image_sha256"])
    pending = [r for r in sorted(rows, key=lambda a: a["image_sha256"]) if r["image_sha256"] not in done]
    pending = pending[: args.limit] if args.limit else pending
    check(pending, "all pages already merged")
    client = ChatClient(MODEL, endpoint=args.endpoint, effort=EFFORT)
    params = {"inventory": sha(base / "inventory.json"), "specification": sha(SPECIFICATION), "pending": len(pending)}
    counts = Counter()
    with run("astra-native", [base / "inventory.json", base / "schema.txt", SPECIFICATION], params, client.identity()) as folder:
        (AREA / ("batch-" + folder.name)).symlink_to(os.path.relpath(folder, AREA), target_is_directory=True)
        with (folder / "outcomes.jsonl").open("x") as outcomes:
            for r in pending:
                row = {"page_id": r["page_id"], "image_sha256": r["image_sha256"], "started": now()}
                try:
                    row.update(merge_page(client, r, base, folder), state="ok")
                except TransportError as exc:
                    row.update(state="transport", reason=str(exc)[:65])
                except (ValueError, TypeError, KeyError, AttributeError) as exc:
                    row.update(state="invalid_output", reason=type(exc).__name__, detail=str(exc)[:120])
                counts[row["state"]] += 1
                print(json.dumps(row, ensure_ascii=False), file=outcomes, flush=True)
                # Stop early on a broken endpoint or a systematically invalid output format.
                if counts["transport"] >= 10 or (counts["ok"] == 0 and counts["invalid_output"] >= 5):
                    break
        write(folder / "summary.json", {"counts": dict(counts), "accepted_total": len(done) + counts["ok"]})
        print(dict(counts))


if __name__ == "__main__":
    main()
