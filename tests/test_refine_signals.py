from types import SimpleNamespace

import pytest

from infra.refine import signals


@pytest.mark.parametrize(
    "text,status",
    [
        ("Class I, level B.", "same"),
        ("Functional class II, recommendation class 1.", "same"),
        ("Class I, Class I.", "same"),
        ("Class IIb", "different"),
        ("Class I and Class IIb", "multiple_values"),
        ("NYHA class II", "no_label"),
        ("Level A", "no_label"),
        ("No label", "no_label"),
    ],
)
def test_requested_class_only(text, status):
    q = {"task_type": "cor", "reference": "Class I"}
    assert signals.compare_labels(q, [{"text": text}]) == status
    assert signals.compare_labels(q, []) == "no_answer"


def test_labels_keep_source_dimensions_and_order():
    q = {"task_type": "loe", "reference": "Level of evidence B-R"}
    assert signals.compare_labels(q, [{"text": "Class I, Level B-R"}]) == "same"
    assert signals.compare_labels(q, [{"text": "Level B-NR"}]) == "different"
    assert signals.compare_labels(dict(q, reference="missing"), []) == "unreadable_reference"
    comparison = {"task_type": "mh_compare", "reference": "first: Class 2a; second: Class III."}

    def check(one, two):
        return signals.compare_labels(comparison, [{"text": one}, {"text": two}])

    assert check("Class IIa", "Class 3") == "same"
    assert check("Class III", "Class IIa") == "different_order"
    assert check("Class I", "Class IIa") == "different"
    assert check("Class IIa", "unspecified") == "incomplete"
    assert signals.compare_labels({"task_type": "entity_target"}, []) is None
    comparison["reference"] = "first: Class I; second: Class I."
    assert check("Class I", "Class I") == "same"
    assert check("Class I", "unspecified") == "incomplete"


def page(level="B", text="Use the west gate after the last train has left"):
    return SimpleNamespace(content_md=f"<tr><td>{text}</td><td><b>IIa</b></td><td>{level}</td></tr>")


def test_rows_and_unresolved_signals():
    claim = "Use the west gate after the last train has left (Class IIa, Level B)."
    assert signals.pair_signal(claim, [page()]) == "same_in_shared_text"
    assert signals.pair_signal(claim, [page("C")]) == "different_in_shared_text"
    assert signals.pair_signal(claim, [page("C"), page()]) == "several_rows"
    assert signals.pair_signal(claim, [page("C", "new separate row")]) == "pair_not_found"
    assert signals.pair_signal(claim, [page("B", "new separate row")]) == "pair_only"
    assert signals.pair_signal(claim, []) == "no_readable_rows"
    assert signals.pair_signal(claim + " Also Level A.", [page()]) == "multiple_pairs"
    assert signals.pair_signal("Just Level A", [page()]) is None


def test_keep_measurements_and_unavailable_sources_separate():
    q = {"question": "Look for 19.5", "task_type": "entity_condition"}
    claims = [{"text": "19.5 and 1 and 42", "pages": ["p"]}, {"text": "outside", "pages": []}]
    doc = SimpleNamespace(content_md="Look for 1")
    out = signals.inspect(q, claims, {"p": doc}.get)
    assert out["numeric_gap"] and out["checks"][0]["numbers_absent_from_ocr"] == 1
    assert out["checks"][0]["new_numbers"] == 2
    assert out["checks"][1]["without_source"]
    assert signals.summary([out])["claims_without_source"] == 1
    assert signals.numbers("X <2 or >5 on 1.25 hours") == {"2", "5", "1.25"}


def test_narrative_labels_and_supplemental_contrast():
    q = {"task_type": "loe", "reference": "Level C", "question": "Which grade applies to the west exit?"}
    direct = {
        "text": "The west exit carries a Class of recommendation of IIb and a Level of evidence of C.",
        "pages": ["w"],
    }
    extra = {"text": "The east exit has a different rule, Class III and Level B.", "pages": ["e"]}
    result = signals.inspect(q, [direct, extra], {}.get)
    assert result["requested_grade"] == "multiple_values"
    assert result["opening_grade"] == "same"
    assert signals.inspect(q, [extra, direct], {}.get)["opening_grade"] == "different"
    assert signals.printed("The COR is IIa, evidence level is B-NR.") == {
        "class": ["iia"],
        "level": ["b-nr"],
    }


def test_extra_detail_does_not_inherit_the_row_of_the_question():
    q = {"question": "Use the west gate after the last train has left", "task_type": "entity_condition"}
    answer = {"text": "At the east gate use Class III, Level C.", "pages": ["both"]}
    data = SimpleNamespace(
        content_md=page().content_md + "<tr><td>East gate rule</td><td>III</td><td>C</td></tr>"
    )
    result = signals.inspect(q, [answer], {"both": data}.get)
    assert result["checks"][0]["grade_pair"] == "pair_only"
    assert not result["paired_grade_flag"]


def test_document_year_is_disclosed_without_treating_it_as_proof():
    q = {"task_type": "entity_target", "question": "Where?"}
    doc = SimpleNamespace(content_md="At the gate", year=2025)

    def inspect(text):
        return signals.inspect(q, [{"text": text, "pages": ["p"]}], {"p": doc}.get)

    year = inspect("The 2025 edition.")
    assert year["numeric_gap"] and not year["numeric_gap_beyond_year"]
    assert year["checks"][0]["numbers_matching_document_year_only"] == 1
    assert inspect("In 2025 there were 23 gates.")["numeric_gap_beyond_year"]
