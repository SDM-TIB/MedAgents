"""Synthetic exact-page, image-identity and paired denominator checks."""

import pytest

from paper import citation_audit as audit

CATALOGUE = {"p1": "aa", "p2": "bb", "p3": "cc", "p4": "aa"}
ROW = {"question_id": "q", "family_id": "f", "answerable": True, "audience": "expert", "status": "answered"}


def answer(*claims, qid="q", unseen=()):
    return {
        "question_id": qid,
        "claims": [{"pages": list(pages)} for pages in claims],
        "pages_unseen": list(unseen),
    }


def test_repeated_boxes_and_placements():
    row = {"question_id": "q", "page_id": "p1", "image_sha256": "aa"}
    assert audit.references([row, row], CATALOGUE) == {"q": {"p1"}}
    with pytest.raises(ValueError, match="catalogue"):
        audit.references([{**row, "page_id": "p2"}], CATALOGUE)


@pytest.mark.parametrize(
    "response,flags",
    [
        (answer(["p1", "p2"], ["p1"]), "exact any_page all_pages all_images cited"),
        (answer(["p4", "p2"]), "any_page all_images extra cited"),
        (answer(["p2", "p1", "p3"]), "any_page all_pages all_images extra cited"),
        (answer(["p1", "p2", "unknown"]), "any_page all_pages all_images invalid cited"),
        (answer(["p1", "p2"], unseen=["p2"]), "any_page invalid cited"),
        (answer(["p1", "p2"], []), "any_page all_pages all_images cited"),
        (answer([]), ""),
        (answer(["unknown"]), "invalid"),
    ],
)
def test_exact_does_not_reward_duplicates_or_invalid_extras(response, flags):
    out = audit.indicators(ROW, response, {"p1", "p2"}, CATALOGUE)
    assert set(out) == set(audit.METRICS)
    assert {name for name, value in out.items() if value} == set(flags.split())


@pytest.mark.parametrize("status", ["insufficient", "protocol_breach", "format", "error"])
def test_failed_response_cannot_match_by_accident(status):
    out = audit.indicators({**ROW, "status": status}, answer(["p1"]), {"p1"}, CATALOGUE)
    assert not any(out.values())


def test_complete_pairs_include_failures_and_exclude_gaps():
    scores = [
        ROW,
        {**ROW, "question_id": "r", "status": "error", "family_id": "g"},
        {**ROW, "question_id": "g", "answerable": False, "status": "insufficient"},
    ]
    targets = {"q": {"p1"}, "r": {"p2"}}
    responses = [answer(qid="r"), answer(qid="q"), answer(qid="g")]
    base = audit.measure(scores, responses, targets, CATALOGUE)
    responses[1] = answer(["p1"])
    candidate = audit.measure(scores, responses, targets, CATALOGUE)
    out = audit.summarize({"a": base, "b": candidate}, {"pair": {"baseline": "a", "candidate": "b"}})
    change = out["contrasts"]["pair"]
    assert change["n"] == 2 and change["improved"] == 1 and change["estimate"] == 0.5
    assert change["ci95"] == [0, 1] and change["descriptive_only"]
    assert out["arms"]["b"]["exact"] == 1


def test_rejects_misaligned_inputs():
    with pytest.raises(ValueError, match="one to one"):
        audit.measure([ROW], [answer([]), answer([])], {"q": {"p1"}}, CATALOGUE)
    with pytest.raises(ValueError, match="Reference availability"):
        audit.measure([ROW], [answer([])], {}, CATALOGUE)


def test_late_registration_is_refused(monkeypatch, tmp_path):
    monkeypatch.setattr(audit, "location", lambda phase: tmp_path)
    with pytest.raises(ValueError, match="before the test"):
        audit.freeze()
