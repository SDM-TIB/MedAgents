"""Synthetic checks of the BRINK entry point and the offline reply boundary."""

import csv
import json
import zipfile
from contextlib import closing

import pytest

from benchmark.resolve_brink import GuideLineKGIndex, build, parse_list_field
from infra.replay_questions import digest, offline, verify_attempts


def graph(tmp_path, keys=("unit-test",)):
    path = tmp_path / "example.zip"
    with zipfile.ZipFile(path, "x") as archive:
        for i, key in enumerate(keys):
            unit = {
                "source": {"document_key": key, "document_sha256": str(i) * 64, "page_ids": [str(i)]},
                "text_units": [
                    {
                        "text_unit_id": "tu_0001",
                        "verbatim_text": "The example refers to a hexagon.",
                        "entities": [{"entity_id": "e_1", "surface_form": "hexagon"}],
                        "normative_assertions": [{"assertion_id": "na_1", "target_entity_ids": ["e_1"]}],
                        "source_grade_records": [{"grade_record_id": "gr_1"}],
                    }
                ],
            }
            archive.writestr(f"KG/level4-json/lu_{i}_n0001.json", json.dumps(unit))
    return path


def table(tmp_path, pairs):
    path = tmp_path / "in.tsv"
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(
            ["id", "question", "answer", "rule", "rule_index", "grounding", "complexity", "hops"]
        )
        for i, (q, a) in enumerate(pairs):
            writer.writerow([i, q, a, "r", 1, q, "example", 1])
    return path


def test_accounting_and_duplicate_flag(tmp_path):
    q = "unit-test_n0001/na_1"
    a = "['unit-test_n0001/e_1']"
    source = table(tmp_path, [(q, a), (q, a), (q, "PRESENT"), ("unanchored", a), ("bad_n1/na_1", a)])
    archive, out = graph(tmp_path), tmp_path / "new"
    summary = build(source, archive, out)
    assert (summary["total_rows"], summary["discarded_total"], summary["candidates_total"]) == (5, 3, 2)
    rows = [json.loads(s) for s in (out / "resolved_candidates.jsonl").read_text().splitlines()]
    assert rows[0]["resolved_node"]["targets"] == ["hexagon"]
    assert rows[0]["resolved_answers"][0]["label"] == "hexagon"
    assert rows[1]["duplicate_of_brink_id"] == "0"
    assert summary["candidates_unique_text"] == 1
    with pytest.raises(FileExistsError):
        build(source, archive, out)


def test_keys_are_unique_and_scoped(tmp_path):
    with closing(GuideLineKGIndex(graph(tmp_path, ("unit-test", "unit-two")))) as index:
        assert index.resolve_node("unit-test_n0001", "gr_1")["kind"] == "source_grade_record"
        assert index.resolve_node("unit-tw_n0001", "tu_0001")["kind"] == "text_unit"
        with pytest.raises(ValueError, match="Ambiguous"):
            index.map_unit("unit_n0001")


def test_same_document_key_in_multiple_members_is_ambiguous(tmp_path):
    with pytest.raises(ValueError, match="Duplicate document"):
        GuideLineKGIndex(graph(tmp_path, ("sample", "sample")))


def test_study_inputs_must_match_before_writing(tmp_path):
    target = tmp_path / "new"
    with pytest.raises(ValueError, match="Study input mismatch"):
        build(table(tmp_path, [("q", "a")]), graph(tmp_path), target, study=True)
    assert not target.exists()
    assert parse_list_field("a + b") == ["a + b"]


def attempt(body, *, number=1, truncated=False):
    content = None if truncated else "ok"
    choice = {"message": {"content": content}, "finish_reason": "length" if truncated else "stop"}
    return {
        "attempt": number,
        "request": body,
        "meta": {"stage": "test"},
        "response": {"choices": [choice]},
        "content": content,
        "status": 200,
        "ok": not truncated,
        "request_sha256": digest(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()),
    }


def test_use_logged_retry_only_after_truncation():
    body = {"model": "fixture", "max_tokens": 10}
    first = attempt(body, truncated=True)
    second = attempt({**body, "max_tokens": 30}, number=2)
    assert verify_attempts([first, second], body, first["meta"]) == second
    with pytest.raises(ValueError, match="extra attempt"):
        verify_attempts([attempt(body), second], body, first["meta"])


@pytest.mark.parametrize("key", ["model", "max_tokens", "messages"])
def test_prompt_or_parameter_drift_fails_before_using_answer(key):
    body = {"model": "fixture", "max_tokens": 10, "messages": [{"content": "Which shape?"}]}
    row = attempt(body)
    with pytest.raises(ValueError, match="parameters"):
        verify_attempts([row], {**body, key: "changed"}, row["meta"])


def test_replay_rejects_answer_substitution_and_live_io():
    body = {"model": "fixture", "max_tokens": 10}
    row = attempt(body)
    with pytest.raises(ValueError, match="reply"):
        verify_attempts([{**row, "content": "substituted"}], body, row["meta"])
    with pytest.raises(RuntimeError, match="network"):
        offline("socket.connect", ())
