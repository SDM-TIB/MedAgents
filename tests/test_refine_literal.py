from types import SimpleNamespace

import pytest

from infra.refine import literal


def probe(kind, ref, *claims):
    return literal.wording({"task_type": kind, "reference": ref}, [{"text": c} for c in claims])


@pytest.mark.parametrize(
    "text, phrase, extra",
    [
        ("Class I", True, False),
        ("Class Ⅰ.", True, False),
        ("Class II", False, False),
        ("Class I (Level B)", True, True),
        ("Class I and Class IIa.", False, False),
        ("Class I then Class I.", False, False),
        ("A useful intervention", False, False),
        ("The notice does NOT say Class I.", True, False),  # documented limitation
    ],
)
def test_requested_dimension(text, phrase, extra):
    result = probe("cor", "Recommended (Class I).", text)
    assert result["literal"] is phrase and result["other_label"] is extra


def test_comparison_order_multiplicity_and_other_grading_dimension():
    ref = "A: Class III; B: Class IIa."
    assert probe("mh_compare", ref, "Class III", "class IIa")["literal"]
    assert not probe("mh_compare", ref, "Class IIa", "Class III")["literal"]
    assert not probe("mh_compare", ref, "Class III")["literal"]
    result = probe("loe", "Level of evidence B-NR", "Class I, level B-NR.")
    assert result["literal"] and result["other_label"]
    assert not probe("loe", "Level of evidence B-NR", "Class I, level B.")["literal"]
    assert not probe("loe", "No label", "No label")["reference_readable"]


def test_entities_must_match_whole_tokens_in_one_claim():
    assert probe("entity_target", "route five", "Take route five.")["literal"]
    assert not probe("entity_target", "route five", "Take this route", "Five more")["literal"]
    assert not probe("entity_condition", "paint", "painting")["literal"]
    assert not probe("entity_condition", "≥ 90%", "< 90%")["literal"]
    assert not probe("entity_condition", "paint")["literal"]


def document(text):
    return SimpleNamespace(content_md=text, layout=[{"box": [5, 5, 50, 50], "text": text}])


def test_other_target_and_additional_pages_are_distinct():
    text = "alpha beta gamma delta one two three four five six seven eight"
    pages = {k: document(text) for k in ("ref", "other", "alt")}
    pages["unrelated"] = document("another text")
    pages["ref"].layout.append({"box": [0, 0, 5, 5], "text": "another text " * 25})
    q = {
        "question": "Read alpha and beta",
        "evidence": [{"page_id": k, "box": [5, 5, 9, 10]} for k in ("ref", "other")],
    }

    def count(*ids):
        return literal.duplication(q, [{"pages": ids}], pages.get)

    observed = count("other")
    assert observed["repeat_12_all"] and not observed["repeat_12_alternative"]
    assert observed["largest_repeat"] == 12
    assert count("alt")["repeat_12_terms"]
    assert not count("alt")["repeat_20_terms"]
    assert not count("unrelated")["repeat_12_any"]
    assert not count("ref", "other")["repeat_12_all"]
    assert not count("invalid")["repeat_12_any"]
    assert count()["largest_repeat"] == 0
    pages["other"] = document("different")
    assert count("alt")["repeat_12_any"] and not count("alt")["repeat_12_all"]
    assert not literal.touches([0, 0, 5, 5], [5, 4, 7, 9])


def test_diagnostics_keep_errors_and_separate_gaps():
    from infra.refine import diagnostics as diag
    from infra.refine.observations import MEASURES

    common = {
        "family_id": "work",
        "audience": "expert",
        "seconds": 3,
        "cited_pages": 0,
        "searches": 1,
        "tool_errors": 0,
        "cited_without_image": False,
        "critical_miss": "no_answer",
    }
    common.update({k: False for k in MEASURES})
    question = {
        "reference": "Class I",
        "question": "Which class?",
        "task_type": "cor",
        "evidence": [{"page_id": "p", "box": [1, 1, 5, 5]}],
    }
    questions = {i: dict(question, question_id=i, answerable=i != "c") for i in ("a", "b", "c")}
    data = [
        dict(common, question_id=i, status=s, answerable=i != "c")
        for i, s in zip("abc", ("answered", "error", "insufficient"), strict=True)
    ]
    original = [
        {
            "question_id": d["question_id"],
            "status": d["status"],
            "claims": [{"text": "Class I, Level A", "pages": ["p"]}],
        }
        for d in data
    ]
    with pytest.raises(ValueError):
        diag.enrich(questions, original[::-1], data, {}.get)
    result = diag.summarize(diag.enrich(questions, original, data, {"p": document("word")}.get))
    out = result["overall"]
    assert out["decision"] == [0, 3]
    assert out["labels"] == out["literal"] == out["other_label_on_grade_questions"] == [1, 2]
    assert out["errors"] == 1 and out["phrase"] == [0, 0]
    assert out["repeat_12_all"] == [0, 1] and "literal" not in data[-1]
    assert set(result["task"]) == {"cor"}
    assert diag.compare(data, data)["literal"]["n"] == 2


def test_ocr_diagnostic_distinguishes_returned_page_and_citation():
    from infra.refine import diagnostics as diag

    q = {
        "question_id": "a",
        "question": "Which one?",
        "reference": "Two lanes",
        "task_type": "entity_condition",
        "answerable": True,
        "evidence": [{"page_id": "p", "box": [1, 1, 6, 6]}],
    }
    a = {"question_id": "a", "status": "answered", "claims": [{"text": "both lanes", "pages": ["y"]}]}
    row = {"question_id": "a", "initial_page_ids": ["p", "y"]}
    [actual] = diag.enrich(
        {"a": q}, [a], [row], {"p": document("two <br/> lanes"), "y": document("both lanes")}.get
    )
    assert actual["reference_ocr"] and actual["top10_ocr"]
    assert not actual["cited_ocr"] and not actual["literal"]
    assert "initial_page_ids" not in actual
