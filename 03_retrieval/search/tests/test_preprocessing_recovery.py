"""Finite provider behavior and fail-closed recovery. The network is stubbed throughout."""

import json
from types import SimpleNamespace

import pytest
import requests

from step2.s2_text_search import contextual_prefix as api
from step2.s2_text_search.contextual_prefix import (
    CONTEXT_MODEL,
    Job,
    RemoteFailure,
    Response,
    _remote,
    enrich,
)
from step2.s2_text_search.translate_corpus import fallback_report, passage_issue, translated_units
from step2.shared.records import encode, read, rows


def folder(root, name):
    target = root / "runs" / name
    target.mkdir(parents=True)
    return target


def context_job(count, section=None):
    return Job("context", "pid", count, {"section_path": section or [], "chunks": ["text"] * count})


def answer(values):
    return Response("revision", encode({"outputs": values}), CONTEXT_MODEL, "Synthetic Vendor", "stop")


def test_retains_good_prefixes_and_repairs_only_once(project, monkeypatch):
    attempted = []
    job = context_job(4, ["Chapter 2", "Section"])

    def fake(_, call):
        attempted.append(call)
        if call.repair:
            return answer(["different", "second", "remaining 55", "<b>unsafe</b>"])
        return answer(["first", "", "unsafe 42", None])

    monkeypatch.setattr(api, "_remote", fake)
    flags = {}
    context, _, _, _ = enrich(project, folder(project, "first"), [job], 2, flags=flags)
    assert context["pid"] == ["first", "second", "Chapter 2 > Section", "Chapter 2 > Section"]
    assert flags["context"] == {"pid": {2: "numeric", 3: "markup"}}
    assert [j.repair for j in attempted] == [False, True]
    assert attempted[0].request_id() != attempted[1].request_id()
    assert attempted[0].payload == attempted[1].payload
    assert "remaining 55" not in encode(attempted[1].body())
    repeated = {}
    replay = enrich(project, folder(project, "second"), [job], 0, flags=repeated)
    assert len(attempted) == 2 and repeated == flags and context == replay[0]


@pytest.mark.parametrize(
    "raw",
    [
        "garbage",
        '{"outputs":[]}',
        '{"outputs":[42]}',
        '{"outputs":["<think>DO_NOT_KEEP</think>"]}',
        '{"unexpected":"DO_NOT_KEEP"}',
    ],
)
def test_unusable_prefixes_revert_to_empty_path_and_never_log_extraneous_text(project, monkeypatch, raw):
    monkeypatch.setattr(
        api, "_remote", lambda *_: Response("revision", raw, CONTEXT_MODEL, "Vendor", "stop")
    )
    out = folder(project, "error")
    flags = {}
    context, _, _, _ = enrich(project, out, [context_job(1)], 2, flags=flags)
    assert context["pid"] == [""] and flags["context"]["pid"] == {0: "missing"}
    assert read(out / "calls.json")["submitted"] == 2
    assert "DO_NOT_KEEP" not in "".join(p.read_text() for p in out.iterdir())
    assert len(list((project / "build/search-cache").glob("*.json"))) == 1


def test_keyed_translation_rejects_bad_siblings_only(project, monkeypatch):
    source = ["Befund", "Alter 12,5", "Gewicht", "Druck", "Herz", "Datum", "Körper"]
    job = Job("corpus_en", "pid", len(source), {"language": "de", "passages": source})
    body = job.body()
    values = json.loads(body["messages"][1]["content"])["passages"]
    assert values["p003"] == "Druck"
    schema = body["response_format"]["json_schema"]["schema"]["properties"]["outputs"]
    assert set(values) == set(schema["required"])
    raw = (
        '{"outputs":{"p002":"Weight","p001":"Age 12.5","p000":"Finding",'
        '"p003":"<b>pressure</b>","p004":"Heart","p004":"Body","p006":42}}'
    )
    monkeypatch.setattr(api, "_remote", lambda *_: Response("rev", raw, CONTEXT_MODEL, "Vendor", "stop"))
    flags = {}
    out = folder(project, "translation")
    *_, corpus = enrich(project, out, [job], 1, flags=flags)
    assert [corpus["pid"][s] for s in source] == [
        "Finding",
        "Alter 12,5",
        "Weight",
        "Druck",
        "Herz",
        "Datum",
        "Körper",
    ]
    assert len(flags["corpus_en"]["pid"]) == 5
    assert read(out / "calls.json")["submitted"] == 1


@pytest.mark.parametrize(
    ("source", "altered"),
    [
        ("Dosis -10 mg", "Dose 10 mg"),
        ("Intervall 1/2", "Interval 1-2"),
        ("≤ 12,5%", "≤ 12.5%"),
        ("Schwelle &lt; 10", "Threshold &gt; 10"),
        ("Volumen m²", "Volume m³"),
        ("Kopf", "Title<i>"),
        ("Kopf", "Title|next"),
        ("Wert ≥ 50", "Value > 50"),
        ("Wert 20–40", "Value 20 to 40"),
        ("Kategorie 0,15", "Category 0,16"),
    ],
)
def test_literal_protection(source, altered):
    assert passage_issue(source, altered)


def test_seam_guard_prevents_numeric_change_after_join():
    page = {
        "content_md": "Wort1234 Zeichen",
        "chunks": ["Wort12", "34 Zeichen"],
        "lang": "de",
        "section_path": [],
        "figures": [],
    }
    flags = {"context": {}, "corpus_en": {}}
    target = {"p": {"Wort12": "Word12 trailing", "34 Zeichen": "34 Characters"}}
    arms, details = fallback_report({"p": page}, {"p": ["prefix", "prefix"]}, target, flags)
    assert target["p"] == {"Wort12": "Wort12", "34 Zeichen": "34 Characters"}
    assert arms["bm25_en_page"]["fallback_units"] == 1
    assert arms["bm25_en_chunk"]["unit_fraction"] == 0.5
    assert list(details["p"]["corpus_en"].values()) == ["joined_structure"]
    originals = [
        {"id": key, "text": text}
        for key, text in zip(
            ["page:p:0", "chunk:p:0", "chunk:p:1"], [page["content_md"], *page["chunks"]], strict=True
        )
    ]
    items = {r["id"]: {"page_id": "p", "unit": r["id"].split(":")[0]} for r in originals}
    projected = translated_units({"p": page}, items, originals, target)
    assert projected[0]["text"] == "Wort1234 Characters"


def test_retries_obey_limit_and_log_only_approved_data(project, monkeypatch):
    delays = []
    sent = []

    def intercept(self, url, **options):
        assert self.trust_env is False and url == api.OPENROUTER
        sent.append(options["json"])
        if len(sent) == 1:
            raise requests.Timeout("DO_NOT_KEEP")
        if len(sent) == 2:
            return SimpleNamespace(status_code=429, headers={"Retry-After": "30"})
        if len(sent) == 3:
            return SimpleNamespace(status_code=503)
        result = {
            "model": CONTEXT_MODEL,
            "provider": "Synthetic Vendor",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": '{"outputs":["ok"]}',
                        "reasoning": "DO_NOT_KEEP",
                        "reasoning_details": [{"text": "DO_NOT_KEEP"}],
                    },
                }
            ],
            "usage": {"forbidden_metadata": "DO_NOT_KEEP"},
        }
        return SimpleNamespace(status_code=200, json=lambda: result)

    monkeypatch.setattr(api._Controller, "_wait", lambda _, delay: delays.append(delay))
    monkeypatch.setattr(requests.Session, "post", intercept)
    monkeypatch.setattr(api, "_key", lambda *_: "DO_NOT_KEEP")
    monkeypatch.setattr(api, "_remote", _remote)
    out = folder(project, "backoff")
    assert enrich(project, out, [context_job(1)], 4)[0]["pid"] == ["ok"]
    assert len(sent) == 4 and delays[-2] == 30 and 8 <= delays[-1] < 9
    attempts = list(rows(out / "attempts.jsonl"))
    assert [r["status"] for r in attempts] == [200, None, 429, 503, 200]
    assert attempts[-1]["provider"] == "Synthetic Vendor"
    assert attempts[-1]["model"] == CONTEXT_MODEL and attempts[-1]["route"] == "openrouter"
    assert attempts[-1]["code_sha256"] == api.preprocessing_digest()
    assert "DO_NOT_KEEP" not in "".join(p.read_text() for p in out.iterdir())
    assert "DO_NOT_KEEP" not in next((project / "build/search-cache").glob("*.json")).read_text()


@pytest.mark.parametrize(
    ("status", "limit", "calls"), [(402, 10, 1), (401, 10, 1), (429, 10, 4), (503, 2, 2)]
)
def test_stop_on_402_and_finite_network_retries(project, monkeypatch, status, limit, calls):
    sent = []

    def offline(*_):
        sent.append(status)
        raise RemoteFailure(status, "simulated")

    monkeypatch.setattr(api._Controller, "_wait", lambda *_: None)
    monkeypatch.setattr(api, "_remote", offline)
    out = folder(project, "aborted")
    with pytest.raises((RemoteFailure, ValueError)):
        enrich(project, out, [context_job(1)], limit, workers=1)
    assert len(sent) == calls
    assert read(out / "calls.json") == {"submitted": calls, "limit": limit, "route_stopped": status == 402}
    assert not list((project / "build/search-cache").iterdir())
    assert next(rows(out / "preprocessing.jsonl"))["abort"]


def test_max_calls_includes_context_repairs(project, monkeypatch):
    monkeypatch.setattr(api, "_remote", lambda *_: answer([]))
    out = folder(project, "budget")
    with pytest.raises(ValueError, match="call limit"):
        enrich(project, out, [context_job(1)], 1)
    assert read(out / "calls.json")["submitted"] == 1
    assert not list((project / "build/search-cache").iterdir())


def test_cache_pins_version_route_code_and_rejects_tampering(project, monkeypatch):
    job = context_job(1)
    local = Job(job.task, job.key, job.count, job.payload, 8000, "release")
    saved = job.request_id()
    assert saved != local.request_id()
    with monkeypatch.context() as patch:
        patch.setattr(api, "CACHE_VERSION", "earlier")
        assert saved != job.request_id()
    with monkeypatch.context() as patch:
        patch.setattr(api, "preprocessing_digest", lambda: "revised")
        assert saved != job.request_id()
    enrich(project, folder(project, "original"), [job], 1)
    path = project / "build/search-cache" / (saved + ".json")
    record = read(path)
    record["responses"][0]["raw"] = '{"outputs":["tampered"]}'
    path.write_text(encode(record))
    with pytest.raises(ValueError, match="Damaged"):
        enrich(project, folder(project, "changed"), [job], 0)
    with pytest.raises(ValueError, match="configured limit"):
        enrich(project, folder(project, "changed-route"), [local], 0)
