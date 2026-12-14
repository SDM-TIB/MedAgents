"""Reconcile submitted page digests using all three OCR readings and the original image."""

from __future__ import annotations

import io, json, os, sys, tempfile, shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from infra.record import ROOT, run, sha, write, now
from infra.vision import digest, obj, picture, text
from corpus.pipeline.blocks import CHANNELS, compact, blocks, reconcile, region
from corpus.pipeline.ocr3 import inventory
from PIL import Image


OCR = ROOT / "build/ocr"
OUTPUT = ROOT / "build/page_ocr"
INSTRUCTION = (HERE / "editor.txt").read_text()
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "crop",
            "description": "See a magnified subregion of the original page.",
            "parameters": {
                "type": "object",
                "properties": {
                    "box": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 4,
                        "maxItems": 4,
                        "description": "[left,top,right,bottom] in normalized full-page coordinates from 0 to 1000.",
                    }
                },
                "required": ["box"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Bash or python3 with Pillow in an isolated workspace with page.webp and blocks.json. Use an optional view.png to display a result.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
]


def code(command, path, readings):
    from agent.harness.sandbox import Sandbox

    with tempfile.TemporaryDirectory(dir=ROOT / "build") as t:
        workspace = Path(t)
        shutil.copyfile(path, workspace / "page.webp")
        write(workspace / "blocks.json", readings)
        s = Sandbox(workspace, None, max_file_bytes=1 << 24)
        result = s.run(command, 8, 3000)
        fp = s.resolve_inside("view.png")
        im = None
        if fp and fp.is_file() and not fp.is_symlink() and fp.stat().st_size < 12_000_000:
            with Image.open(fp) as image:
                if image.width * image.height <= 8_000_000:
                    im = image.convert("RGB")
                    im.thumbnail((1740, 1740))
        return f"exit {result.exit_code}\n" + result.output, im


def auxiliary(calls, page, path, readings, folder, n):
    details = []
    obs = []
    for j, c in enumerate(calls):
        fn = c["function"]
        im = None
        try:
            if j >= 2:
                raise ValueError("tool count exceeded")
            args = obj(fn["arguments"])
            if fn["name"] == "crop":
                im = region(page, args["box"], scale=3)
                note = "Requested region: " + str(args["box"])
            elif fn["name"] == "bash":
                note, im = code(args["command"], path, readings)
            else:
                raise ValueError("unknown tool name")
        except Exception as e:
            note = "Tool failed: " + type(e).__name__
        if im is not None:
            im.save(folder / f"detail-{n}-{j}.png")
            details.extend([text("Detail for " + c["id"]), picture(im)])
            note += ". Image follows."
        obs.append(dict(role="tool", tool_call_id=c["id"], content=note))
    if details:
        obs.append(dict(role="user", content=details))
    return obs


def detail(readings):
    for kind in ("table", "diagram", "figure", "footnote", "chart", "table_footnote"):
        for b in readings.values():
            if b["type"] == kind:
                l, t, r, d = b["box"]
                if r - l > 18 and d - t > 5:
                    return [max(0, l - 4), max(0, t - 4), min(1000, r + 4), min(1000, d + 4)]
    return None


def atomic(path, content):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(content)
    try:
        os.link(f.name, path)
    except FileExistsError:
        if path.read_bytes() != content:
            raise
    finally:
        os.unlink(f.name)


def deliver(page, out, key, *, proof=False, destination=None):
    location = "build/figures/verified" if proof else "build/figures"
    target = OUTPUT / "verified" if proof else OUTPUT
    if destination is not None:
        if proof or not destination.resolve().is_relative_to((ROOT / "runs").resolve()):
            raise ValueError("isolated experiment requires a private run directory")
        target = destination
        location = str((destination.parent / "figures").relative_to(ROOT))
    for i, fig in enumerate(out["figures"], 1):
        binary = io.BytesIO()
        page.crop(fig["box"]).save(binary, format="PNG")
        fp = ROOT / f"{location}/{key}-{i:03}.png"
        atomic(fp, binary.getvalue())
        fig.update(file=str(fp.relative_to(ROOT)), sha256=sha(fp))
    if out["figures"]:
        refs = "\n".join(f"![Figure {n}]({f['file']})" for n, f in enumerate(out["figures"], 1))
        out["content_md"] = (out["content_md"] + "\n\n" + refs).strip()
    atomic(target / (key + ".json"), (json.dumps(out, sort_keys=True, ensure_ascii=False) + "\n").encode())


def edit(client, folder, path, key, proof=None, *, destination=None):
    try:
        return edit_one(client, folder, path, key, proof, destination=destination)
    finally:
        client.close()


def edit_one(client, folder, path, key, proof=None, *, destination=None):
    root = folder / key
    root.mkdir(exist_ok=False)
    if sha(path) != key:
        raise ValueError("image hash")
    with Image.open(path) as im:
        page = im.convert("RGB")
    sources = {x: OCR / x / (key + ".json") for x in CHANNELS.values()}
    rows = {x: json.loads(p.read_bytes()) for x, p in sources.items()}
    for x, row in rows.items():
        if row["image_sha256"] != key or tuple(row["size"]) != page.size or row["model"] != x:
            raise ValueError("source mismatch")
    hashes = {x: sha(p) for x, p in sources.items()}
    readings, warnings = blocks(rows, page.size)
    zoom = None if proof else detail(readings)
    data = [text("Original page."), picture(path)]
    if proof:
        proof.add_views(root, data, readings, page.size, hashes)
    if zoom:
        data.extend(
            [text(f"Detail of {zoom} in normalized page coordinates."), picture(region(page, zoom))]
        )
    data.append(
        text(
            "OCR alternatives:\n" + json.dumps(compact(readings), ensure_ascii=False, separators=(",", ":"))
        )
    )
    write(root / "inputs.json", dict(key=key, inputs=hashes, automatic_crop=zoom))
    instruction = INSTRUCTION
    if proof:
        instruction += "\n\n" + (HERE / "proof.txt").read_text()
    msgs = [dict(role="system", content=instruction), dict(role="user", content=data)]
    num_calls = 0
    repaired = False
    repairs = 0
    for step in range(6 if proof else 4):
        can_use = step < (3 if proof else 2) and not repaired
        res = client.call(root, f"turn-{step}", msgs, tools=TOOLS if can_use else None, max_tokens=6500)
        m = res["message"]
        if m.get("tool_calls") and can_use:
            msgs.append(dict(role="assistant", content=m.get("content") or "", tool_calls=m["tool_calls"]))
            msgs += auxiliary(m["tool_calls"], proof.large if proof else page, path, readings, root, step)
            num_calls += len(m["tool_calls"])
            continue
        try:
            decision = obj(m.get("content") or "")
            if res["finish_reason"] == "length":
                raise ValueError("response truncated")
            if proof:
                decision = proof.verify(decision)
            output = reconcile(decision, readings, page.size)
        except (ValueError, TypeError, KeyError, AttributeError) as e:
            if repairs >= (2 if proof else 1):
                raise
            repaired = True
            repairs += 1
            msgs += [
                dict(role="assistant", content=(m.get("content") or "")[:18000]),
                dict(
                    role="user",
                    content="The program failed validation: "
                    + str(e)[:160]
                    + (
                        ". Return the entire corrected outer proof JSON including all views. Recheck the zooms."
                        if proof
                        else ". Return a complete corrected JSON program, retaining the original content. Reference existing IDs as much as possible."
                    ),
                ),
            ]
            continue
        output.update(
            image_sha256=key,
            source_ocr_sha256=digest(hashes),
            inputs=hashes,
            model=client.model,
            run_id=folder.name,
            raw_sha256=digest(decision),
            source_warnings=warnings,
            zoom=zoom,
            tool_calls=num_calls,
            repaired=repaired,
            updated_at=now(),
        )
        write(root / "decision.json", decision)
        target = OUTPUT
        if proof:
            output["proof"] = proof.finish(root, step)
            target = OUTPUT / "verified"
        deliver(page, output, key, proof=bool(proof), destination=destination)
        if destination is not None:
            target = destination
        write(root / "derived.json", dict(sha256=sha(target / (key + ".json"))))
        return dict(
            image_sha256=key,
            flags=len(output["flags"]),
            figures=len(output["figures"]),
            calls=num_calls,
            repaired=repaired,
            base=output["base"],
        )
    raise ValueError("tool round limit")


def pending(files):
    return [
        k
        for k in sorted(files)
        if not (OUTPUT / (k + ".json")).exists()
        and all((OCR / x / (k + ".json")).exists() for x in CHANNELS.values())
    ]


if __name__ == "__main__":
    from corpus.pipeline.terra_books import main

    main()
