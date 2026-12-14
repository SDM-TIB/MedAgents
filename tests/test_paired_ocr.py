import json
from hashlib import sha256

import pytest
from PIL import Image

from corpus.compare.measure import overlap, paired, plain, snapshot, tokens
from corpus.compare.sample import kind, take
from corpus.pipeline.materialize import inspection_register
from corpus.pipeline.vlm_merge import deliver
from infra.record import sha


def test_pairs():
    c = [{"doc_id": str(i % 10), "image_sha256": sha256(str(i).encode()).hexdigest()} for i in range(120)]
    a = take("short", c)
    assert a == take("short", c[::-1])
    assert len({r["image_sha256"] for r in a}) == 50
    assert {sum(r["doc_id"] == d for r in a) for d in map(str, range(10))} == {5}
    with pytest.raises(ValueError):
        take("short", c[:49])
    assert kind([{"type": "table"}, {"type": "image"}]) == "figure"
    assert kind([{"type": "text", "content": "w" * 3499}]) == "short"
    assert kind([{"type": "text", "content": "w" * 3500}]) == "dense"
    assert kind([]) is None


def test_multiset():
    assert overlap(["x", "x", "y"], ["y", "x"]) == 0.8
    example = "![Figure 2](study/34.png)\n<table><tr><td>12,5%</td><td>β</td></tr></table> sign &lt; 10"
    assert tokens(plain(example)) == ["12.5", "β", "sign", "10"]
    assert tokens(plain("cardio-\nlogy")) == tokens("CARDIOLOGY")
    assert plain("1 < 3 and 4 > 2") == "1 < 3 and 4 > 2"


def test_overlap_bootstrap_pairing():
    items = [
        {"eligible_text": True, "astra": {"text": x}, "terra": {"text": 0.5}, "family": f}
        for x, f in [(1, "a"), (0.5, "a"), (0, "b")]
    ]
    q = paired(items, "text")
    assert q["n"] == 3 and q["difference"] == 0 and q["same"] == 1
    assert q["interval"] == [-0.5, 0.25]
    assert paired(items[:1], "text")["interval"] is None


def test_blinded_snapshot():
    d = {
        "content_md": "![Figure 9](runs/<arm>/my.png)",
        "figures": [],
        "section_path": [],
        "layout_json": [],
    }
    assert "arm" not in json.dumps(snapshot(d))


def test_proof_set(tmp_path):
    k = "0" * 64
    report = tmp_path / (k + ".json")
    report.write_text(json.dumps({"proof": {"action": "keep"}}))
    reg = tmp_path / "fixed.tsv"
    reg.write_text("image_sha256\tdecision_sha256\tinspection\n" + k + "\t" + sha(report) + "\tkeep\n")
    assert inspection_register(reg, tmp_path) == {k}
    report.write_text("{}")
    with pytest.raises(ValueError):
        inspection_register(reg, tmp_path)
    with pytest.raises(ValueError):
        deliver(Image.new("RGB", (90, 90)), {"figures": []}, k, destination=tmp_path)
