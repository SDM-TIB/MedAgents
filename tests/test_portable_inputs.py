"""Synthetic fixtures only. These tests run without credentials, network or GPU libraries."""

import hashlib
import json
import shutil
import sqlite3
import struct
from contextlib import closing
from pathlib import Path

import pymupdf as pdf
import pytest
from PIL import Image

from corpus.pipeline import inputs, ocr_local


def make_pdf(path, labels=("First", "Second", "First")):
    path.parent.mkdir(exist_ok=True, parents=True)
    with pdf.open() as doc:
        for label in labels:
            page = doc.new_page(width=400, height=230)
            page.insert_text((40, 80), label)
        doc.save(path, no_new_id=True)
    return inputs.sha(path)


def rows(path, table):
    with inputs.read_only(path) as db:
        return [dict(row) for row in db.execute(f"SELECT * FROM {table} ORDER BY 1")]


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_native_words_in_stream_order(rotation):
    with pdf.open() as doc:
        p = doc.new_page(width=210, height=330)
        assert inputs.words(p) == []
        p.insert_text((25, 210), "Lower 12")
        p.insert_text((25, 40), "Upper")
        p.set_rotation(rotation)
        result = inputs.words(p)
        assert [x[4] for x in result] == ["Lower", "12", "Upper"]
        for raw, actual in zip(p.get_text("words", sort=False), result, strict=True):
            box = pdf.Rect(*raw[:4]) * p.rotation_matrix
            assert actual[:4] == [
                round(z * 1000 / u, 2) for z, u in zip(box, [p.rect.width, p.rect.height] * 2, strict=True)
            ]
            assert actual[4:] == list(raw[4:])


def test_portable_content_addresses_and_families(tmp_path):
    source = tmp_path / "source"
    a = make_pdf(source / "a.PDF")
    b = make_pdf(source / "nested/b.pdf", ("Cover",))
    shutil.copyfile(source / "a.PDF", source / "alias.pdf")
    work = tmp_path / "work"
    work.mkdir()
    catalog = inputs.prepare(source, work)
    assert catalog == work / "catalog.sqlite"
    docs = rows(catalog, "documents")
    assert {d["doc_id"] for d in docs} == {a, b}
    assert sorted(d["duplicate_source_count"] for d in docs) == [0, 1]
    assert len(rows(catalog, "families")) == 2
    assert len(list((work / "images").glob("*.webp"))) == 3
    assert rows(catalog, "page_ocr") == []
    pages = rows(catalog, "pages")
    assert len(pages) == 4
    for p in pages:
        assert p["page_id"] == f"{p['doc_id']}_p{p['page_num']:04d}"
        assert p["printed_page"] is None
        image = work / p["image_relpath"]
        assert image == work / "images" / (inputs.sha(image) + ".webp")
        with Image.open(image) as im:
            assert im.size == (p["width_px"], p["height_px"])
            assert (
                hashlib.sha256(struct.pack(">II", *im.size) + im.convert("RGB").tobytes()).hexdigest()
                == p["rendered_sha256"]
            )
    assert inputs.sha(inputs.prepare(source, tmp_path / "repeat")) == inputs.sha(catalog)
    mapped = inputs.prepare(source, tmp_path / "mapped", {a: "same", "nested/b.pdf": "same"})
    (family,) = rows(mapped, "families")
    assert (family["family_id"], family["doc_count"], family["page_count"]) == ("same", 2, 4)
    with pytest.raises(FileExistsError):
        inputs.prepare(source, work)
    for conflict in ({"a.PDF": "one", a: "two"}, {"missing.pdf": "one"}):
        with pytest.raises(ValueError):
            inputs.prepare(source, tmp_path / "failed", conflict)
        assert not (tmp_path / "failed").exists()


@pytest.mark.parametrize("populated", [False, True])
def test_catalog_import_keeps_split_lineage_and_omits_transcripts(tmp_path, populated):
    original = tmp_path / "original"
    make_pdf(original / "input.pdf")
    src = tmp_path / "catalog"
    db = inputs.prepare(original, src)
    root = tmp_path / "asset root"
    root.mkdir()
    (src / "images").rename(root / "assets")
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(
            "UPDATE documents SET source_sha256=?,source_page_start=11,source_page_end=13,is_split=1",
            ("a" * 64,),
        )
        conn.execute(
            """UPDATE pages SET image_relpath=replace(image_relpath,'images/','assets/'),
                     source_sha256=?,source_page_num=page_num+10,source_page_id=?||printf('_p%04d',page_num+10),
                     printed_page='iv',source_aliases_json='["alias"]'""",
            ("a" * 64, "a" * 64),
        )
        if populated:
            conn.execute(
                "INSERT INTO page_ocr(page_id,content_md) SELECT page_id,'old transcription' FROM pages"
            )
    before = {p: inputs.sha(p) for d in (src, root) for p in d.rglob("*") if p.is_file()}
    work = tmp_path / "imported"
    target = inputs.from_catalog(db, root, work)
    assert rows(target, "page_ocr") == []
    assert len(rows(db, "page_ocr")) == (3 if populated else 0)
    for table in ("families", "documents", "pages"):
        expected = rows(db, table)
        if table == "pages":
            for item in expected:
                item["image_relpath"] = f"images/{item['image_sha256']}.webp"
        assert rows(target, table) == expected
    for tag in ("images", "pdfs"):
        for p in (work / tag).iterdir():
            assert p.stem == inputs.sha(p)
            p.write_bytes(b"change only the copy")
    assert before == {p: inputs.sha(p) for p in before}


@pytest.mark.parametrize("subdir", ["pdfs", "images"])
def test_corrupt_source_aborts_without_partial_catalog(tmp_path, subdir):
    make_pdf(tmp_path / "pdfs/source.pdf")
    source = tmp_path / "src"
    db = inputs.prepare(tmp_path / "pdfs", source)
    next((source / subdir).iterdir()).write_bytes(b"invalid")
    with pytest.raises(ValueError, match="checksum"):
        inputs.from_catalog(db, source, tmp_path / "destination")
    assert not (tmp_path / "destination").exists()


# Exercise the real child process framing and staging without importing an OCR library.
STUB = """
import base64, json, os, sys
from pathlib import Path
from PIL import Image
model = sys.argv[1]
assert model in json.loads(Path("models.json").read_text())
fault = os.environ.get("TEST_OCR_FAULT")
for file in sorted(Path("images").glob("*.webp")):
    if fault == "skip":
        break
    with Image.open(file) as im:
        size = list(im.size)
    result = {"finish":"stop","text":"sample"} if model=="chandra" else []
    data = {"image_sha256":file.stem,"model":model,"size":size,"result":result}
    if fault == "size":
        data["size"] = [1,1]
    line = "CC_ROW " + base64.b64encode(json.dumps(data).encode()).decode()
    print(line)
    if fault == "duplicate":
        print(line)
    if fault == "interrupt":
        raise SystemExit(4)
"""


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    make_pdf(tmp_path / "source/input.pdf")
    work = tmp_path / "workspace"
    inputs.prepare(tmp_path / "source", work)
    stub = tmp_path / "stub"
    stub.mkdir()
    shutil.copyfile(ocr_local.HERE / "models.json", stub / "models.json")
    (stub / "gpu_ocr.py").write_text(STUB)
    monkeypatch.setattr(ocr_local, "HERE", stub)
    monkeypatch.delenv("TEST_OCR_FAULT", raising=False)
    return work


@pytest.mark.parametrize("channel", ocr_local.CHANNELS)
def test_unique_ocr_and_resume(workspace, channel):
    work = workspace
    assert ocr_local.run(work, channel) == 2
    records = list((work / "ocr" / channel).glob("*.json"))
    assert len(records) == 2
    revision = json.loads((ocr_local.HERE / "models.json").read_bytes())[channel][1]
    for path in records:
        row = json.loads(path.read_bytes())
        assert set(row) == {"model", "image_sha256", "size", "result", "revision"}
        assert (row["model"], row["image_sha256"], row["revision"]) == (channel, path.stem, revision)
    (ocr_local.HERE / "gpu_ocr.py").unlink()
    assert ocr_local.run(work, channel) == 0
    data = json.loads(records[0].read_bytes())
    for field in ("revision", "size", "model", "image_sha256", "result"):
        records[0].write_text(json.dumps({**data, field: None}))
        with pytest.raises(ValueError):
            ocr_local.run(work, channel)


def test_interrupted_worker_keeps_only_complete_outputs(workspace, monkeypatch):
    monkeypatch.setenv("TEST_OCR_FAULT", "interrupt")
    with pytest.raises(RuntimeError, match="status 4"):
        ocr_local.run(workspace, "miner")
    (existing,) = (workspace / "ocr/miner").glob("*.json")
    before = existing.stat().st_ino, inputs.sha(existing)
    monkeypatch.delenv("TEST_OCR_FAULT")
    assert ocr_local.run(workspace, "miner") == 1
    assert before == (existing.stat().st_ino, inputs.sha(existing))
    assert not list(workspace.glob(".miner-*"))


@pytest.mark.parametrize(
    ("fault", "error"), [("duplicate", ValueError), ("size", ValueError), ("skip", RuntimeError)]
)
def test_bad_stream(workspace, monkeypatch, fault, error):
    monkeypatch.setenv("TEST_OCR_FAULT", fault)
    with pytest.raises(error):
        ocr_local.run(workspace, "chandra")
    assert not list(workspace.glob(".chandra-*"))


def test_rejects_bad_channel_and_unbound_assets(workspace):
    with pytest.raises(ValueError, match="Expected"):
        ocr_local.run(workspace, "layout")
    ocr_local.run(workspace, "paddle")
    unexpected = workspace / "ocr/paddle/unknown.json"
    unexpected.write_text("{}")
    with pytest.raises(ValueError, match="Unexpected"):
        ocr_local.run(workspace, "paddle")
    unexpected.unlink()
    next((workspace / "images").iterdir()).write_bytes(b"bad")
    with pytest.raises(ValueError, match="Image hash"):
        ocr_local.run(workspace, "paddle")


def test_worker_gpu_requirement_without_loading_a_gpu(workspace, capfd):
    # Intercept the CUDA query before invoking the released entry point. No ML imports.
    original = Path(inputs.__file__).with_name("gpu_ocr.py")
    (ocr_local.HERE / "gpu_ocr.py").write_text(
        "import runpy, sys, types\n"
        "sys.modules['torch'] = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))\n"
        f"runpy.run_path({str(original)!r}, run_name='__main__')\n"
    )
    with pytest.raises(RuntimeError, match="GPU process exited"):
        ocr_local.run(workspace, "miner")
    assert "GPU required" in capfd.readouterr().err
    assert not list((workspace / "ocr/miner").glob("*.json"))


def test_rejects_an_escaping_catalog_path_without_writing_the_workspace(tmp_path):
    make_pdf(tmp_path / "pdfs/file.pdf")
    root = tmp_path / "source"
    db = inputs.prepare(tmp_path / "pdfs", root)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("UPDATE documents SET pdf_relpath='../pdfs/file.pdf'")
    with pytest.raises(ValueError, match="traversal"):
        inputs.from_catalog(db, root, tmp_path / "output")
    assert not (tmp_path / "output").exists()
