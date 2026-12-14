"""Synthetic fixtures only. No model, credential, network, GPU or subprocess is used."""

import hashlib
import json
import os
import socket
import subprocess
from pathlib import Path

import pymupdf as pdf
import pytest
from PIL import Image

from corpus.pipeline import client, inputs, merge, portable
from corpus.pipeline.captions import INSTRUCTION as CAPTION_PROMPT
from corpus.pipeline.portable_utils import digest, load

IDENTITY = {"id": "test-model", "effort": None}
SECRET = "mock " + "credential for an offline test"
FIGURE = [100, 400, 750, 830]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("tests must not open sockets or start processes")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(subprocess, "Popen", refuse)
    monkeypatch.setattr(os, "system", refuse)


def make_pdf(path):
    """Page 1 with a captioned graphic. Pages 2 and 3 are pixel-identical."""
    path.parent.mkdir(parents=True)
    with pdf.open() as doc:
        page = doc.new_page(width=400, height=300)
        page.insert_text((40, 50), "Heading One")
        page.insert_text((40, 80), "Body text 12 mg")
        page.draw_rect(pdf.Rect(40, 120, 300, 250), color=(0, 0, 1), fill=(0.6, 0.8, 1))
        page.insert_text((40, 270), "Figure 1 Sample chart")
        for _ in range(2):
            page = doc.new_page(width=400, height=300)
            page.insert_text((40, 50), "Second page")
            page.draw_rect(pdf.Rect(40, 120, 300, 250), color=(1, 0, 0), fill=(1, 0.8, 0.6))
        doc.save(path, no_new_id=True)


def ocr_records(work):
    pins = load(Path(merge.__file__).with_name("models.json"))
    with inputs.read_only(work / "catalog.sqlite") as db:
        pages = db.execute(
            "SELECT image_sha256,width_px,height_px,page_num FROM pages ORDER BY page_num"
        ).fetchall()
    keys = []
    for key, w, h, num in pages:
        if key in keys:
            continue
        keys.append(key)
        title = "Heading One" if num == 1 else "Second page"
        results = {
            "chandra": {
                "finish": "stop",
                "text": f'<div data-bbox="100 100 600 200" data-label="Section-Header"><h2>{title}</h2></div>'
                '<div data-bbox="100 400 750 830" data-label="Image"><img alt="generated description"/></div>'
                + (
                    '<div data-bbox="100 880 700 930" data-label="Caption"><p>Figure 1 Sample chart</p></div>'
                    if num == 1
                    else ""
                ),
            },
            "miner": [
                {"type": "text", "bbox": [0.1, 0.1, 0.6, 0.2], "content": title},
                {"type": "image", "bbox": [0.1, 0.4, 0.75, 0.83], "content": ""},
            ],
            "paddle": [{"type": "text", "box": [110, 80, 660, 160], "text": title, "finish": "stop"}],
        }
        for channel, result in results.items():
            folder = work / "ocr" / channel
            folder.mkdir(parents=True, exist_ok=True)
            row = {
                "model": channel,
                "image_sha256": key,
                "size": [w, h],
                "result": result,
                "revision": pins[channel][1],
            }
            (folder / f"{key}.json").write_text(json.dumps(row) + "\n")
    return keys


@pytest.fixture
def work(tmp_path):
    make_pdf(tmp_path / "source/guide.pdf")
    work = tmp_path / "work"
    inputs.prepare(tmp_path / "source", work)
    first, second = ocr_records(work)
    merge.packets(work)
    return work, first, second


def program(first):
    if first:
        return {
            "base": "C",
            "order": ["C1", "N1", "C2", "C3"],
            "changes": [
                {"id": "N1", "text": "Body text 12 mg", "type": "text", "box": [100, 230, 500, 290]},
                {"id": "C2", "text": "Label A 5%"},
            ],
            "section_path": ["Heading One"],
            "printed_page": "1",
            "figures": [{"box": FIGURE, "caption": "Figure 1 Sample chart"}],
            "blank": False,
            "uncertainties": [],
        }
    return {
        "base": "M",
        "order": [],
        "changes": [],
        "section_path": [],
        "printed_page": None,
        "figures": [{"box": FIGURE, "caption": ""}],
        "blank": False,
        "uncertainties": ["top margin: faint mark"],
    }


class Model:
    """A scripted stand-in for the endpoint, addressed by the page image and the turn count."""

    def __init__(self, first, fail=()):
        self.first, self.fail, self.sessions, self.prompts = first, set(fail), [], []

    def answer(self, prompt, digests):
        self.prompts.append(prompt)
        if prompt.startswith(CAPTION_PROMPT):
            packet = json.loads(prompt.split("[SOURCE PACKET]\n", 1)[1].split("\n", 1)[0])
            turn = prompt.count("[READ-ONLY PDF TOOL]") + prompt.count("[FORMAT CHECK]")
            if not turn:
                self.sessions.append(packet["page_id"])
            reply = dict(
                action="keep",
                caption="",
                source_page=packet["page"],
                kind="chart",
                crop_status="complete",
                note="",
            )
            if packet["page"] == 1:
                return json.dumps([{"tool": "pdf_page", "page": 2, "box": [0, 0, 500, 500]}, reply][turn])
            if packet["page"] == 2:
                return json.dumps(
                    {**reply, "action": "describe", "caption": "Orange rectangle below one text line."}
                )
            return json.dumps(
                {
                    **reply,
                    "action": "transcribe",
                    "caption": "Figure 2 Printed label",
                    "crop_status": "partial",
                    "note": "right edge cut",
                }
            )
        assert prompt.startswith(merge.INSTRUCTION + "\n\n" + merge.SCHEMA + "\n\n[PAGE DATA]\n")
        key = digests[0]
        turn = prompt.count("[YOUR TOOL REQUEST]") + prompt.count("[YOUR RESPONSE]")
        if not turn:
            self.sessions.append(key)
        if key in self.fail:
            raise client.TransportError("synthetic outage")
        if key != self.first:
            return json.dumps(program(False))
        return [
            json.dumps({"tool": "crop", "box": FIGURE}),
            json.dumps({"tool": "bash", "command": "head -c 40 words.json"}),
            json.dumps({"tool": "bash", "command": "python -c 'import os; os.system(\"id\")'"}),
            "not json",
            "```json\n" + json.dumps(program(True)) + "\n```",
        ][turn]

    def send(self, prompt, images):
        return self.answer(prompt, [inputs.sha(Path(p)) for p in images]), {"total_tokens": 1}

    def post(self, request, timeout):
        assert request.full_url == "https://models.example/v1/chat/completions"
        assert request.get_header("Authorization") == "Bearer " + SECRET
        body = json.loads(request.data)
        assert (
            body["model"] == "test-model"
            and body["reasoning_effort"] == "low"
            and len(body["messages"]) == 1
        )
        text, *pictures = body["messages"][0]["content"]
        digests = []
        for part in pictures:
            kind, data = part["image_url"]["url"].split(";base64,")
            assert kind in ("data:image/webp", "data:image/png")
            digests.append(hashlib.sha256(__import__("base64").b64decode(data)).hexdigest())
        content = self.answer(text["text"], digests)
        return (
            200,
            json.dumps(
                {"choices": [{"message": {"content": content}}], "usage": {"total_tokens": 3}}
            ).encode(),
            {},
        )


def rows(path, query):
    with inputs.read_only(path) as db:
        return [dict(r) for r in db.execute(query)]


def test_prompt_bytes_are_the_study_instruction():
    here = Path(merge.__file__).parent
    pinned = {
        "merge.txt": "d97ce7771e3b02d7c5fc93294386b0d75c57def526cac17970d82342d399a4a9",
        "schema-example.txt": "ccc569d5da61bd056211ce9e7bb087942c675f4706ebcc19be863d0c683d81c4",
        "caption.txt": "13c668dc081ca226ec3b464503f288c5e58626bc237b293b85c118bb598aaf85",
    }
    for name, expected in pinned.items():
        assert inputs.sha(here / name) == expected
    words = [[10.04, 20.5, 30.26, 40.0, "Word", 0, 0, 0]]
    choices = {"C1": {"type": "text", "box": [0, 0, 10, 10], "text": "Wört"}}
    assert merge.page_prompt(words, choices) == (
        merge.INSTRUCTION
        + "\n\n"
        + merge.SCHEMA
        + "\n\n[PAGE DATA]\nImage 1 = page.webp. The original page.pdf is available in your tool workspace."
        "\nPDF words with positions (full precision and line/block indices in words.json):\n"
        '[[10,20,30,40,"Word"]]'
        "\nOCR alternatives (complete original records also available in the tool workspace):\n"
        '[["C1","text",[0,0,10,10],"Wört"]]'
        "\n[END PAGE DATA]\nReturn the eight-field program or request a tool."
    )


def test_both_phases_through_the_command_line(work, monkeypatch, capsys):
    work, first, second = work
    model = Model(first)
    monkeypatch.setattr(client, "_post", model.post)
    monkeypatch.setattr(client.time, "sleep", lambda s: None)
    monkeypatch.setenv("TEST_KEY", SECRET)
    api = [
        "--endpoint",
        "https://models.example/v1/",
        "--model",
        "test-model",
        "--effort",
        "low",
        "--key-env",
        "TEST_KEY",
    ]
    assert portable.main(["merge", "--work", str(work), "--workers", "2", *api]) == 0
    assert sorted(model.sessions) == sorted([first, second])  # the duplicate page is edited once
    (run,) = [p for p in (work / "merge").iterdir() if p.is_dir()]
    item = run / first

    requests = [load(item / f"turn-{i}-request.json") for i in range(5)]
    assert requests[0]["prompt"] == merge.page_prompt(
        load(work / "packets" / first / "words.json"), load_blocks(work, first)
    )
    assert all(r["prompt_sha256"] == hashlib.sha256(r["prompt"].encode()).hexdigest() for r in requests)
    assert [len(r["images"]) for r in requests] == [1, 2, 2, 2, 2] and requests[0]["images"] == [first]
    assert requests[4]["prompt"].endswith("\nReturn the complete final JSON program now.")
    assert "[FORMAT ERROR]" in requests[4]["prompt"]
    crop, text, refused = (load(item / f"tool-{i}.json") for i in range(3))
    assert crop["receipt"].startswith("Tool exit 0.") and crop["image_sha256"] == inputs.sha(
        item / "detail-0.png"
    )
    assert (
        text["receipt"]
        == "Tool exit 0. Output:\n" + (work / "packets" / first / "words.json").read_text()[:40]
    )
    assert refused["receipt"].startswith("Tool exit 126.") and refused["image_sha256"] is None
    with Image.open(item / "detail-0.png") as detail:
        assert max(detail.size) > 1100  # rendered from the PDF, beyond the page image resolution

    assert portable.main(["export", "--work", str(work)]) == 0
    pages = rows(work / "merged.sqlite", "SELECT * FROM page_ocr ORDER BY page_id")
    assert len(pages) == 3 and {p["vlm_model"] for p in pages} == {"test-model"}
    one = pages[0]
    ref = f"![Figure 1](figures/{first}-001.png)"
    assert one["content_md"] == "\n\n".join(
        ["## Heading One", "Body text 12 mg", ref, "Label A 5%", "Figure 1 Sample chart"]
    )
    layout = json.loads(one["layout_json"])
    assert [b["type"] for b in layout] == ["section_header", "text", "figure", "figure_text", "caption"]
    assert layout[3]["origin"] == "editor" and layout[1]["box"] == [110, 190, 550, 239]
    assert json.loads(one["section_path"]) == ["Heading One"]
    assert pages[1]["content_md"] == pages[2]["content_md"] and "generated description" not in str(pages)
    with (
        Image.open(work / "images" / f"{first}.webp") as page,
        Image.open(work / f"figures/{first}-001.png") as crop,
    ):
        box = json.loads(one["figures"])[0]["box"]
        assert crop.convert("RGB").tobytes() == page.convert("RGB").crop(box).tobytes()
    export_dir = work / "merge-export"
    assert [json.loads(x)["page_id"] for x in (export_dir / "page_ocr.jsonl").read_text().splitlines()] == [
        p["page_id"] for p in pages
    ]
    assert len((export_dir / "lineage.jsonl").read_text().splitlines()) == 2
    retained = [json.loads(x) for x in (export_dir / "retained.jsonl").read_text().splitlines()]
    assert [r["added"][0]["id"] for r in retained] == ["C2"]
    assert load(export_dir / "publication.json")["database_sha256"] == inputs.sha(work / "merged.sqlite")
    assert portable.main(["export", "--work", str(work)]) == 0  # repeatable

    assert portable.main(["captions", "--work", str(work), *api]) == 0
    assert portable.main(["finalize", "--work", str(work)]) == 0
    final = rows(work / "corpus.sqlite", "SELECT * FROM page_ocr ORDER BY page_id")
    figures = [json.loads(p["figures"])[0] for p in final]
    assert [f["caption_origin"] for f in figures] == ["printed", "generated", "recovered"]
    assert [f["caption"] for f in figures] == [
        "Figure 1 Sample chart",
        "Orange rectangle below one text line.",
        "Figure 2 Printed label",
    ]
    assert [f["caption_before"] for f in figures] == ["Figure 1 Sample chart", "", ""]
    assert [f["caption_source_page"] for f in figures] == [1, 2, 3]
    assert figures[2]["crop_status"] == "partial" and figures[2]["caption_note"] == "right edge cut"
    assert {f["caption_model"] for f in figures} == {"test-model"}
    for before, after in zip(pages, final, strict=True):  # page evidence is unchanged by phase 2
        assert all(before[k] == after[k] for k in ("content_md", "layout_json", "section_path"))
    (crun,) = [p for p in (work / "captions").iterdir() if p.is_dir()]
    key = final[0]["page_id"] + "_f001"
    asked = load(crun / key / "turn-0-request.json")
    packet = json.loads(asked["prompt"].split("[SOURCE PACKET]\n", 1)[1])
    assert asked["prompt"].startswith(CAPTION_PROMPT + "\n\n[SOURCE PACKET]\n")
    assert (
        packet["caption"] == "Figure 1 Sample chart"
        and packet["pages"] == 3
        and packet["document"] == "document.pdf"
    )
    assert asked["images"] == [first, json.loads(final[0]["figures"])[0]["sha256"]]
    assert (
        len(load(crun / key / "turn-1-request.json")["images"]) == 3
        and (crun / key / "detail-0.png").is_file()
    )
    ledger = [json.loads(x) for x in (work / "caption-export/lineage.jsonl").read_text().splitlines()]
    assert [x["origin"] for x in ledger] == ["printed", "generated", "recovered"]
    assert portable.main(["status", "--work", str(work)]) == 0
    assert '"captions": {\n    "ok": 3' in capsys.readouterr().out

    for path in work.rglob("*"):  # no credential in any record
        if path.is_file():
            assert SECRET.encode() not in path.read_bytes()
    for folder in (run, crun):
        manifest = load(folder / "manifest.json")
        assert manifest["abort"] is None and manifest["models"]["endpoint"] == "https://models.example/v1"
        assert all(inputs.sha(folder / n) == h for n, h in manifest["outputs_sha256"].items())

    assert portable.finalize(work) == work / "corpus.sqlite"
    for relative, error in [
        ("caption-export/page_ocr.jsonl", "row stream changed"),
        ("caption-export/lineage.jsonl", "ledgers changed"),
        ("merge-export/retained.jsonl", "ledgers changed"),
    ]:
        path = work / relative
        payload = path.read_bytes()
        path.write_bytes(payload + b" ")
        with pytest.raises(ValueError, match=error):
            portable.finalize(work)
        path.write_bytes(payload)


def load_blocks(work, key):
    from corpus.pipeline.blocks import blocks

    data = {c: load(work / "ocr" / c / f"{key}.json") for c in ("chandra", "miner", "paddle")}
    return blocks(data, tuple(data["miner"]["size"]))[0]


def test_duplicate_pages_share_one_packet(work):
    work, first, second = work
    inventory = load(work / "packets/inventory.json")
    assert [len(r["placements"]) for r in inventory] == [1, 2] and all(
        r["method"] == "insert_pdf" for r in inventory
    )
    assert sorted(p.name for p in (work / "packets").iterdir() if p.is_dir()) == sorted([first, second])
    with pdf.open(work / "packets" / first / "page.pdf") as one:
        assert len(one) == 1 and inputs.words(one[0]) == load(work / "packets" / first / "words.json")
    assert merge.packets(work) == work / "packets/inventory.json"


def test_interrupted_merge_resumes_without_repeating_pages(work):
    work, first, second = work
    broken = Model(first, fail=[second])
    summary = merge.merge(work, broken.send, IDENTITY, workers=1)
    assert summary["counts"] == {"ok": 1, "transport": 1} and summary["accepted_total"] == 1
    with pytest.raises(ValueError, match="not merged yet"):
        merge.export(work)
    model = Model(first)
    assert merge.merge(work, model.send, IDENTITY)["accepted_total"] == 2
    assert model.sessions == [second]
    assert merge.merge(work, model.send, IDENTITY)["counts"] == {} and model.sessions == [second]
    # Two runs can start within one second, so identify them by content, not by name.
    runs = sorted(
        (work / "merge").iterdir(), key=lambda p: not (p / second / "turn-0-error.json").is_file()
    )
    assert len(runs) == 2 and (runs[0] / second / "turn-0-error.json").is_file()
    assert load(runs[1] / "start.json")["parameters"]["prior"] == {
        runs[0].name: inputs.sha(runs[0] / "manifest.json")
    }
    merge.export(work)
    assert len(rows(work / "merged.sqlite", "SELECT page_id FROM page_ocr")) == 3


def test_invalid_programs_are_rejected_after_two_repairs(work):
    work, first, second = work
    calls = []

    def send(prompt, images):
        calls.append(prompt)
        return json.dumps({**program(False), "order": ["M1", "M1"]}), {}

    summary = merge.merge(work, send, IDENTITY, workers=1, limit=1)
    assert summary["counts"] == {"invalid_output": 1} and len(calls) == 3
    assert "[FORMAT ERROR] order must list unique existing block ids" in calls[2]
    (run,) = (p for p in (work / "merge").iterdir() if p.is_dir())
    assert not list(run.glob("pages/*")) and not list(run.glob("*/decision.json"))


def test_stale_or_changed_records_are_refused(work):
    work, first, second = work
    model = Model(first)
    merge.merge(work, model.send, IDENTITY)
    with pytest.raises(ValueError, match="another model"):
        merge.merge(work, model.send, {"id": "other-model", "effort": None})
    (run,) = (p for p in (work / "merge").iterdir() if p.is_dir())
    page = run / "pages" / f"{second}.json"
    original = page.read_bytes()
    page.write_bytes(original.replace(b"Second page", b"Second pagf"))
    with pytest.raises(ValueError, match="changed run artifact"):
        merge.export(work)
    page.write_bytes(original)
    record = work / "ocr/miner" / f"{first}.json"
    kept = record.read_bytes()
    record.write_bytes(kept.replace(b"Heading One", b"Heading Two"))
    with pytest.raises(ValueError, match="input digest"):
        merge.export(work)
    assert not (work / "merged.sqlite").exists() and not (work / "merge-export").exists()
    record.write_bytes(kept)
    merge.export(work)
    assert portable.captions(work, model.send, IDENTITY, limit=1)["accepted_total"] == 1
    with pytest.raises(ValueError, match="another model"):
        portable.captions(work, model.send, {"id": "other-model", "effort": None})
    with pytest.raises(ValueError, match="no caption decision yet"):
        portable.finalize(work)
    portable.captions(work, model.send, IDENTITY)
    answer = min((work / "captions").glob("*/*/turn-0-response.json"))
    answer.write_text(answer.read_text() + " ")
    with pytest.raises(ValueError, match="changed run artifact"):
        portable.finalize(work)
    assert not (work / "corpus.sqlite").exists()


def test_stale_ocr_revision_and_missing_channel(tmp_path):
    make_pdf(tmp_path / "source/guide.pdf")
    work = tmp_path / "work"
    inputs.prepare(tmp_path / "source", work)
    first, _ = ocr_records(work)
    record = work / "ocr/paddle" / f"{first}.json"
    saved = record.read_text()
    record.unlink()
    with pytest.raises(ValueError, match="paddle OCR stage"):
        merge.packets(work)
    assert not (work / "packets").exists()
    record.write_text(json.dumps({**json.loads(saved), "revision": "0" * 40}))
    merge.packets(work)
    summary = merge.merge(work, Model(first).send, IDENTITY, workers=1)
    assert summary["counts"] == {"ok": 1, "invalid_output": 1}


def test_bash_requests_are_read_not_executed(tmp_path):
    (tmp_path / "words.json").write_text("0123456789")
    (tmp_path / "secret.txt").write_text("private")
    read = lambda command: merge.reader(command, tmp_path)
    assert read("cat words.json") == (0, "0123456789")
    assert read("cat ./words.json") == (0, "0123456789")
    assert read("head -c 3 words.json") == (0, "012")
    assert read("tail -c 3 words.json") == (0, "789")
    assert read("tail -c +9 words.json") == (0, "89")
    assert read("wc -c words.json") == (0, "10 words.json\n")
    for command in (
        "cat secret.txt",
        "cat ../words.json",
        "cat /etc/passwd",
        "cat words.json; id",
        "cat words.json | sh",
        "cat $(id) words.json",
        "python -c 'print(1)'",
        "cat 'unterminated",
        "",
    ):
        assert read(command) == (126, merge.REFUSAL)


def test_optional_isolated_shell_receives_a_disposable_copy(work, tmp_path):
    work, first, _ = work
    ws = tmp_path / "ws"
    ws.mkdir()
    merge.workspace(load(work / "packets/inventory.json")[0], work, ws)
    before = {p.name: inputs.sha(p) for p in ws.iterdir()}

    def shell(command, directory):
        assert directory != ws and command == "draw"
        (directory / "words.json").write_text("changed")
        Image.new("RGB", (3000, 10)).save(directory / "view.png")
        return 0, "x" * 20000

    note, image = merge.auxiliary({"tool": "bash", "command": "draw"}, ws, tmp_path, 4, shell)
    assert image == tmp_path / "detail-4.png" and "characters omitted" in note and len(note) < 12100
    with Image.open(image) as im:
        assert im.size == (2160, 7)
    assert before == {p.name: inputs.sha(p) for p in ws.iterdir()}
    with pytest.raises(ValueError):
        merge.auxiliary({"tool": "crop", "box": [0, 0, 0, 10]}, ws, tmp_path, 5)


def test_client_transport(monkeypatch, tmp_path):
    picture = tmp_path / "p.png"
    Image.new("RGB", (2, 2)).save(picture)
    with pytest.raises(ValueError, match="not set"):
        client.ChatClient("https://h/v1", "m", key_env="ABSENT_TEST_KEY")
    for bad in (
        "http://remote.example/v1",
        "ftp://h/v1",
        "https://" + "user:pw" + "@h/v1",
        "https://h/v1?key=1",
    ):
        with pytest.raises(ValueError):
            client.ChatClient(bad, "m", key_env=None)
    monkeypatch.setenv("TEST_KEY", SECRET)
    monkeypatch.setattr(client.time, "sleep", lambda s: None)
    c = client.ChatClient("http://localhost:8000/v1", "m", key_env="TEST_KEY")
    assert SECRET not in json.dumps(c.identity()) and c.identity()["effort"] is None
    body = c.body("exact text", [picture])
    assert body == {
        "model": "m",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "exact text"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,"
                            + __import__("base64").b64encode(picture.read_bytes()).decode()
                        },
                    },
                ],
            }
        ],
    }
    replies = iter(
        [
            (503, b"", {}),
            (
                200,
                json.dumps(
                    {"choices": [{"message": {"content": [{"type": "text", "text": "ok"}]}}]}
                ).encode(),
                {},
            ),
        ]
    )
    monkeypatch.setattr(client, "_post", lambda request, timeout: next(replies))
    assert c.send("q", []) == ("ok", {})
    for status, fatal in ((401, True), (404, True), (400, False), (302, False), (429, True)):
        monkeypatch.setattr(client, "_post", lambda request, timeout, s=status: (s, SECRET.encode(), {}))
        with pytest.raises(client.TransportError) as caught:
            c.send("q", [])
        assert caught.value.fatal is fatal and SECRET not in str(caught.value)
    monkeypatch.setattr(client, "_post", lambda request, timeout: (200, b'{"choices":[]}', {}))
    with pytest.raises(client.TransportError, match="not a chat completion"):
        c.send("q", [])
    assert client._OPENER.handlers and client._NoRedirect().redirect_request() is None


def test_endpoint_from_environment_and_narrow_metadata(monkeypatch, tmp_path):
    monkeypatch.delenv("PORTABLE_ENDPOINT", raising=False)
    monkeypatch.delenv("PORTABLE_MODEL", raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://models.example/v1")
    monkeypatch.setenv("OPENAI_MODEL", "study-vision")
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    session = portable._client(portable._parser().parse_args(["captions", "--work", str(tmp_path)]))
    assert session.identity()["id"] == "study-vision"
    body = {
        "choices": [{"message": {"content": "ok"}}],
        "model": "study-vision-1",
        "usage": {"prompt_tokens": 10, "total_tokens": -8, "provider_details": {"value": SECRET}},
    }
    monkeypatch.setattr(client, "_post", lambda req, timeout: (200, json.dumps(body).encode(), {}))
    assert session.send("prompt", []) == ("ok", {"prompt_tokens": 10, "model_reported": "study-vision-1"})


def test_public_modules_name_no_private_location():
    here = Path(merge.__file__).parent
    files = [here / n for n in ("portable.py", "merge.py", "client.py", "portable_utils.py")]
    docs = here.parents[1] / "docs/portable.md"
    files.append(docs if docs.exists() else here.parents[1] / "README.md")
    for path in files:
        text = path.read_text(encoding="utf-8")
        for banned in (
            "/opt/",
            "infra.",
            "subprocess",
            "os.system",
            "eval(",
            "exec(",
        ):
            assert banned not in text, (path.name, banned)
    assert digest({"b": 1, "a": "ä"}) == hashlib.sha256('{"a":"ä","b":1}'.encode()).hexdigest()
