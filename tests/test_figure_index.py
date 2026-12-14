"""Synthetic fixtures only. No model, credential, network, GPU or subprocess is used."""

import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image
from test_portable import IDENTITY, SECRET, Model, offline, rows, work as page_workspace  # noqa: F401 - shared fixtures

from corpus.pipeline import client, figure_index, figure_ocr, inputs, merge, portable
from corpus.pipeline.portable_utils import load

PROMPT_SHA256 = "d78d6d37549356cdc142bd91465f0610e3fd8c5d4cd3d0e428d7301a80fdaec7"
PROTOCOL_SHA256 = "c59d26f0b53038d43c922b1d75e3d887c5f5dfa0a15acd2a20ecd7bbe60b2af3"
HEAD = figure_ocr.INSTRUCTION + "\n\n[SOURCE GEOMETRY]\n"
ZOOM = [0, 0, 500, 500]
LABELS = [[10, 10, 400, 200, "Naïve β ≥ 5 mg\nLine 2", False], [500, 500, 900, 900, "YES", False]]
MIXED = [[0, 0, 500, 500, "LVEF [unclear]", True], [600, 600, 900, 900, "Stop", False]]


def reading(regions, status="read"):
    return json.dumps({"status": status, "regions": regions}, ensure_ascii=False)


def line(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"


class Reader(Model):
    """Scripted figure readings by crop digest and turn. Other prompts go to the page model."""

    def __init__(self, first, script=None, outage=()):
        super().__init__(first)
        self.script, self.outage, self.crops, self.figure_prompts = script or {}, set(outage), [], []

    def answer(self, prompt, digests):
        if not prompt.startswith(HEAD):
            return super().answer(prompt, digests)
        self.figure_prompts.append(prompt)
        packet = json.loads(prompt[len(HEAD) :].split("\n", 1)[0])
        key = packet["crop_sha256"]
        turn = prompt.count("[PDF ZOOM]") + prompt.count("[FORMAT CHECK]")
        assert digests[0] == key and digests[2] == packet["image_sha256"] and len(digests) >= 3
        if not turn:
            self.crops.append(key)
        if key in self.outage:
            raise client.TransportError("synthetic outage")
        return self.script[key][turn]


@pytest.fixture
def final(page_workspace):  # noqa: F811
    """A finalized three-page workspace. Pages 2 and 3 share one image and therefore one crop."""
    work, first, second = page_workspace
    model = Model(first)
    merge.merge(work, model.send, IDENTITY)
    merge.export(work)
    portable.captions(work, model.send, IDENTITY)
    portable.finalize(work)
    pages = rows(work / "corpus.sqlite", "SELECT page_id,figures FROM page_ocr ORDER BY page_id")
    figures = [json.loads(p["figures"])[0] for p in pages]
    one, two = figures[0]["sha256"], figures[1]["sha256"]
    assert figures[2]["sha256"] == two != one
    return work, first, second, one, two, pages, figures


def standard(first, one, two, **kwargs):
    script = {
        one: [json.dumps({"tool": "zoom", "box": ZOOM}), "not json", reading(LABELS)],
        two: [reading(MIXED, "partial")],
    }
    return Reader(first, script, **kwargs)


def snapshot(work):
    return {
        p.relative_to(work).as_posix(): inputs.sha(p)
        for p in work.rglob("*")
        if p.is_file() and p.name != ".lock"
    }


def runs(work):
    return sorted(p for p in (work / "figure-ocr").iterdir() if p.is_dir())


def test_prompt_and_protocol_bytes_are_the_study_versions():
    here = Path(figure_ocr.__file__).parent
    assert inputs.sha(here / "figure_ocr.txt") == PROMPT_SHA256
    assert inputs.sha(here / "figure_ocr.py") == PROTOCOL_SHA256
    assert (here / "figure_ocr.txt").read_bytes().decode() == figure_ocr.INSTRUCTION


def test_read_and_export_through_the_command_line(final, monkeypatch, capsys):
    work, first, second, one, two, pages, figures = final
    before = snapshot(work)
    model = standard(first, one, two)
    monkeypatch.setattr(client, "_post", model.post)
    monkeypatch.setattr(client.time, "sleep", lambda s: None)
    monkeypatch.setenv("TEST_KEY", SECRET)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://models.example/v1/")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("PORTABLE_ENDPOINT", raising=False)
    monkeypatch.delenv("PORTABLE_MODEL", raising=False)
    api = ["--effort", "low", "--key-env", "TEST_KEY"]
    with pytest.raises(ValueError, match="OPENAI_API_KEY is not set"):
        figure_index.main(["read", "--work", str(work)])
    with pytest.raises(ValueError, match="no reading yet"):
        figure_index.main(["export", "--work", str(work)])
    assert figure_index.main(["read", "--work", str(work), "--workers", "2", *api]) == 0
    assert sorted(model.crops) == sorted([one, two])  # the shared crop is read once

    (run,) = runs(work)
    item = run / one
    requests = [load(item / f"turn-{i}-request.json") for i in range(3)]
    packets = {r["image_sha256"]: r for r in load(work / "packets/inventory.json")}
    packet = {
        "image_sha256": first,
        "crop_sha256": one,
        "box_px": figures[0]["box"],
        "page_size_px": [packets[first]["width_px"], packets[first]["height_px"]],
        "page_pdf_sha256": inputs.sha(work / "packets" / first / "page.pdf"),
    }
    assert all(type(v) is int for v in packet["page_size_px"])
    # The model receives the instruction, this geometry and three images, nothing else.
    assert requests[0]["prompt"] == HEAD + json.dumps(packet, sort_keys=True)
    assert requests[0]["images"] == [one, inputs.sha(item / "graphic.png"), first]
    assert requests[0]["model"] == "test-model" and requests[0]["effort"] == "low"
    assert requests[1]["images"] == [*requests[0]["images"], inputs.sha(item / "detail-0.png")]
    assert requests[1]["prompt"] == (
        requests[0]["prompt"] + "\n[PDF ZOOM] Image 4 is the requested region [0, 0, 500, 500] in image 1."
    )
    assert requests[2]["prompt"].endswith(
        "\n[FORMAT CHECK] Invalid JSON structure. Return the complete object for the original crop."
    )
    for prompt in model.figure_prompts:
        assert "Figure 1 Sample chart" not in prompt and "Heading One" not in prompt
        assert "Orange rectangle" not in prompt and "page_id" not in prompt
    with (
        Image.open(work / figures[0]["file"]) as crop,
        Image.open(item / "graphic.png") as detail,
        Image.open(item / "detail-0.png") as zoom,
    ):
        assert max(detail.size) > 2 * max(crop.size)  # rendered from the PDF, not upsampled pixels
        assert max(zoom.size) > 2 * max(crop.size) and zoom.size != detail.size
    assert load(run / two / "turn-0-request.json")["images"][::2] == [two, second]
    assert load(run / "inventory.json")[two]["placements"] == [p["page_id"] + "_f001" for p in pages[1:]]

    assert figure_index.main(["export", "--work", str(work)]) == 0
    out = work / "figure-index"
    assert sorted(p.name for p in out.iterdir()) == [
        "lineage.jsonl",
        "placements.jsonl",
        "publication.json",
        "readings.jsonl",
        "search.jsonl",
        "summary.json",
    ]
    size = packet["page_size_px"]
    expected = {
        one: dict(image_sha256=first, box_px=figures[0]["box"], status="read", regions=LABELS),
        two: dict(image_sha256=second, box_px=figures[1]["box"], status="partial", regions=MIXED),
    }
    readings = "".join(
        line(
            dict(
                expected[key],
                crop_sha256=key,
                page_size_px=size,
                page_pdf_sha256=inputs.sha(work / "packets" / expected[key]["image_sha256"] / "page.pdf"),
                model="test-model",
                effort="low",
                prompt_sha256=PROMPT_SHA256,
                retrieval_only=True,
            )
        )
        for key in sorted(expected)
    )
    assert (out / "readings.jsonl").read_bytes() == readings.encode()
    placements = "".join(
        line(
            dict(
                id=page["page_id"] + "_f001",
                page_id=page["page_id"],
                figure_on_page=1,
                image_sha256=first if n == 0 else second,
                box_px=figure["box"],
                crop_sha256=figure["sha256"],
            )
        )
        for n, (page, figure) in enumerate(zip(pages, figures, strict=True))
    )
    assert (out / "placements.jsonl").read_bytes() == placements.encode()
    texts = {one: "Naïve β ≥ 5 mg\nLine 2\nYES", two: "Stop"}  # the uncertain region is left out
    search = "".join(line(dict(id=key, text=texts[key])) for key in sorted(texts))
    assert (out / "search.jsonl").read_bytes() == search.encode()
    assert b"[unclear]" not in (out / "search.jsonl").read_bytes()

    ledger = {r["item"]: r for r in map(json.loads, (out / "lineage.jsonl").read_text().splitlines())}
    assert [len(t["images"]) for t in ledger[one]["turns"]] == [3, 4, 4]
    assert ledger[one]["turns"][2]["response_sha256"] == inputs.sha(item / "turn-2-response.json")
    assert ledger[two]["placements"] == [p["page_id"] + "_f001" for p in pages[1:]]
    summary = load(out / "summary.json")
    assert summary["retrieval_only"] is True and summary["status"] == {"read": 1, "partial": 1}
    assert summary["counts"] == {
        "crops": 2,
        "placements": 3,
        "shared_crops": 1,
        "regions": 4,
        "uncertain_regions": 1,
        "search_entries": 2,
        "zoom_requests": 1,
        "format_repairs": 1,
    }
    record = load(out / "publication.json")
    assert record["database"] == inputs.sha(work / "corpus.sqlite") and record["prompt_sha256"] == (
        PROMPT_SHA256
    )
    assert record["model"]["id"] == "test-model" and record["model"]["effort"] == "low"
    assert record["files_sha256"]["readings.jsonl"] == inputs.sha(out / "readings.jsonl")
    manifest = load(run / "manifest.json")
    assert manifest["abort"] is None and record["runs"] == {run.name: inputs.sha(run / "manifest.json")}
    assert all(inputs.sha(run / n) == h for n, h in manifest["outputs_sha256"].items())

    # Repeatable and silent: nothing is called, added or rewritten.
    sealed = snapshot(work)
    assert figure_index.main(["export", "--work", str(work)]) == 0
    assert figure_index.main(["read", "--work", str(work), *api]) == 0
    assert snapshot(work) == sealed and len(model.crops) == 2
    capsys.readouterr()

    # The sidecar adds two folders. Every earlier file, table and caption is byte-identical.
    assert {k: v for k, v in sealed.items() if not k.startswith(("figure-ocr/", "figure-index/"))} == before
    with inputs.read_only(work / "corpus.sqlite") as db:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        stored = " ".join(str(tuple(r)) for r in db.execute("SELECT * FROM page_ocr"))
    assert tables == {"families", "documents", "pages", "page_ocr"}
    assert "Naïve" not in stored and "LVEF" not in stored
    for path in work.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            assert SECRET.encode() not in data
            if "figure-ocr" not in path.parts and "figure-index" not in path.parts:
                assert "Naïve β".encode() not in data and b"LVEF [unclear]" not in data


def test_no_text_and_uncertain_only_readings_stay_out_of_the_search_file(final):
    work, first, second, one, two, pages, figures = final
    script = {
        one: [reading([], "no_text")],
        two: [reading([[5, 5, 90, 90, "[unclear]", True]], "partial")],
    }
    model = Reader(first, script)
    assert figure_index.read(work, model.send, IDENTITY)["accepted_total"] == 2
    out = figure_index.export(work)
    assert (out / "search.jsonl").read_bytes() == b""
    readings = [json.loads(x) for x in (out / "readings.jsonl").read_text().splitlines()]
    assert {r["crop_sha256"]: (r["status"], r["regions"]) for r in readings} == {
        one: ("no_text", []),
        two: ("partial", [[5, 5, 90, 90, "[unclear]", True]]),
    }
    assert all(r["effort"] is None and r["model"] == "test-model" for r in readings)
    assert len((out / "placements.jsonl").read_text().splitlines()) == 3
    assert load(out / "summary.json")["counts"]["search_entries"] == 0


def test_interrupted_reading_resumes_with_pending_crops_only(final):
    work, first, second, one, two, pages, figures = final
    broken = standard(first, one, two, outage=[two])
    summary = figure_index.read(work, broken.send, IDENTITY, workers=1)
    assert summary["counts"] == {"ok": 1, "transport": 1} and summary["accepted_total"] == 1
    with pytest.raises(ValueError, match="1 figures have no reading yet"):
        figure_index.export(work)
    assert not (work / "figure-index").exists()
    with pytest.raises(ValueError, match="another model"):
        figure_index.read(work, broken.send, {"id": "other-model", "effort": None})

    wrong = Reader(first, {two: [reading(MIXED), "[]", reading([], "partial")]})
    summary = figure_index.read(work, wrong.send, IDENTITY)
    assert summary["counts"] == {"invalid_output": 1} and wrong.crops == [two]
    assert "[FORMAT CHECK] Use partial exactly when some region is uncertain." in wrong.figure_prompts[1]

    model = standard(first, one, two)
    assert figure_index.read(work, model.send, IDENTITY, limit=1)["accepted_total"] == 2
    assert model.crops == [two]
    assert figure_index.read(work, model.send, IDENTITY)["counts"] == {} and model.crops == [two]
    found = runs(work)
    assert len(found) == 3
    # Failed attempts stay where they were recorded.
    assert sum((r / two / "turn-0-error.json").is_file() for r in found) == 1
    assert sum((r / two / "turn-2-response.json").is_file() for r in found) == 1
    assert sum((r / two / "result.json").is_file() for r in found) == 1
    out = figure_index.export(work)
    ledger = [json.loads(x) for x in (out / "lineage.jsonl").read_text().splitlines()]
    assert len({r["run"] for r in ledger}) == 2 and len(load(out / "publication.json")["runs"]) == 3


def test_a_stop_request_leaves_the_remaining_crops_unserved(final):
    import threading

    work, first, second, one, two, pages, figures = final
    stop = threading.Event()
    stop.set()
    model = standard(first, one, two)
    summary = figure_index.read(work, model.send, IDENTITY, stop=stop)
    assert summary["unserved"] == 2 and summary["stop"] and model.crops == []
    assert figure_index.read(work, model.send, IDENTITY)["accepted_total"] == 2


def test_replay_and_seals_fail_closed(final):
    work, first, second, one, two, pages, figures = final
    model = standard(first, one, two)
    figure_index.read(work, model.send, IDENTITY)
    (run,) = runs(work)
    item = run / one

    def refused(path, change, error):
        kept = path.read_bytes()
        path.chmod(0o600)
        path.write_bytes(change(kept))
        with pytest.raises(ValueError, match=error):
            figure_index.export(work)
        path.write_bytes(kept)
        assert not (work / "figure-index").exists()

    refused(item / "turn-2-response.json", lambda b: b.replace(b"YES", b"NO"), "changed run artifact")
    # Without the seal of the run, the replay itself still binds every record.
    manifest = (run / "manifest.json").read_bytes()
    (run / "manifest.json").unlink()
    refused(item / "turn-2-response.json", lambda b: b.replace(b"YES", b"NO"), "figure reading replay")
    refused(
        item / "turn-0-response.json", lambda b: b.replace(b"500, 500", b"400, 500"), "request identity"
    )
    refused(item / "turn-1-request.json", lambda b: b.replace(b"untrusted", b"trusted"), "request identity")
    refused(
        item / "turn-0-request.json", lambda b: b.replace(b'"test-model"', b'"other"'), "request identity"
    )
    refused(item / "graphic.png", lambda b: b + b" ", "PDF view")
    refused(item / "detail-0.png", lambda b: b + b" ", "PDF view")
    refused(run / two / "result.json", lambda b: b.replace(b"Stop", b"Stay"), "changed reading")
    extra = item / "turn-3-response.json"
    extra.write_bytes((item / "turn-2-response.json").read_bytes())
    with pytest.raises(ValueError, match="unreplayed turn record"):
        figure_index.export(work)
    extra.unlink()
    (run / "manifest.json").write_bytes(manifest)

    refused(work / figures[0]["file"], lambda b: b + b" ", "Source digest mismatch")
    refused(work / "packets" / second / "page.pdf", lambda b: b + b" ", "Source digest mismatch")
    refused(work / "corpus.sqlite", lambda b: b + b" ", "differs from its export record")
    refused(work / "caption-export/lineage.jsonl", lambda b: b + b" ", "published ledgers changed")
    refused(work / "packets/inventory.json", lambda b: b + b" ", "another model, prompt, program or input")

    out = figure_index.export(work)
    target = out / "search.jsonl"
    kept = target.read_bytes()
    target.write_bytes(kept.replace(b"Stop", b"Go"))
    with pytest.raises(ValueError, match="published figure index changed"):
        figure_index.export(work)
    target.write_bytes(kept)
    assert figure_index.export(work) == out


def test_one_crop_digest_with_two_sources_is_refused():
    a, b, c = (hashlib.sha256(x).hexdigest() for x in (b"a", b"b", b"c"))
    packets = {
        k: {"width_px": 1100, "height_px": 825, "page_pdf_sha256": hashlib.sha256(k.encode()).hexdigest()}
        for k in (a, b)
    }

    def entry(ref, image, box, file="figures/x-001.png", size=(1100, 825)):
        link = dict(
            id=ref,
            page_id=ref[:-5],
            figure_on_page=int(ref[-3:]),
            image_sha256=image,
            box_px=box,
            crop_sha256=c,
        )
        return link, dict(size=list(size), page=f"images/{image}.webp", figure=file)

    box = [1, 2, 30, 40]
    grouped = figure_index.group([entry("p1_f001", a, box), entry("p2_f001", a, box)], packets)
    assert list(grouped) == [c] and grouped[c]["placements"] == ["p1_f001", "p2_f001"]
    assert grouped[c]["packet"] == dict(
        image_sha256=a,
        crop_sha256=c,
        box_px=box,
        page_size_px=[1100, 825],
        page_pdf_sha256=packets[a]["page_pdf_sha256"],
    )
    assert grouped[c]["pdf"] == f"packets/{a}/page.pdf"
    for other in (
        entry("p2_f001", b, box),  # same crop bytes on another page image and PDF packet
        entry("p2_f001", a, [1, 2, 30, 41]),
        entry("p2_f001", a, box, file="figures/y-001.png"),
    ):
        with pytest.raises(ValueError, match="one crop digest with different"):
            figure_index.group([entry("p1_f001", a, box), other], packets)
    with pytest.raises(ValueError, match="repeated placement"):
        figure_index.group([entry("p1_f001", a, box)] * 2, packets)
    with pytest.raises(ValueError, match="page size differs"):
        figure_index.group([entry("p1_f001", a, box, size=(1100, 826))], packets)
    with pytest.raises(ValueError, match="no source packet"):
        figure_index.group([entry("p1_f001", c, box)], packets)


def test_module_and_guide_name_no_private_location():
    here = Path(figure_index.__file__).parent
    guide = here.parents[1] / "docs/figure-index.md"
    files = [here / "figure_index.py", guide if guide.exists() else here.parents[1] / "figure-index.md"]
    for path in files:
        text = path.read_text(encoding="utf-8")
        for banned in ("/opt/", "/home/", "infra.", "native", "subprocess", "os.system", "eval(", "exec("):
            assert banned not in text, (path.name, banned)
    source = files[0].read_text(encoding="utf-8")
    assert "from .figure_ocr import inspect_crop, search_string" in source
    assert "urllib" not in source and "socket" not in source and "import requests" not in source


def test_page_aliases_require_identical_bytes(tmp_path):
    payload = b"same page raster"
    image = hashlib.sha256(payload).hexdigest()
    crop = "e" * 64
    packets = {image: dict(width_px=120, height_px=90, page_pdf_sha256="b" * 64)}
    entries = []
    for i, name in enumerate(("collection.webp", "volume.webp")):
        (tmp_path / name).write_bytes(payload)
        link = dict(id=f"p{i}_f001", crop_sha256=crop, image_sha256=image, box_px=[1, 2, 30, 40])
        entries.append((link, dict(size=[120, 90], page=name, figure="figures/z-001.png")))
    row = figure_index.group(entries, packets, work=tmp_path)[crop]
    assert row["placements"] == ["p0_f001", "p1_f001"]
    assert row["page"] == "collection.webp"
    for name in ("collection.webp", "volume.webp"):
        (tmp_path / name).write_bytes(payload + b"X")
        with pytest.raises(ValueError, match="page alias digest differs"):
            figure_index.group(entries, packets, work=tmp_path)
        (tmp_path / name).write_bytes(payload)
