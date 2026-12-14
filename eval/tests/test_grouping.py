"""Synthetic checks for exact identifier and image binding."""

import pytest

from eval import content, core, evidence_blind
from eval.judge import JudgeFailure, validate


def test_atom_groups_require_every_id_and_reject_duplicate_json_keys():
    response = {"claims": [{"text": "First", "pages": []}, {"text": "Second", "pages": []}],
                "answer": "First. Second."}

    def missing(kind, instruction, data, schema):
        return {"exhaustive": True, "unlinked": [], "groups": {"C1": {"atoms": ["First"]}}}

    with pytest.raises(JudgeFailure):
        content.atomize(missing, "Question", response)
    with pytest.raises(ValueError):
        core.loads('{"C1": {"atoms": []}, "C1": {"atoms": []}}')


def test_evidence_binds_each_citation_group_and_image_enum():
    class Pages:
        catalogue = {"page-a": {}, "page-b": {}}

        def load(self, pid):
            return {"page_id": pid, "width_px": 100, "height_px": 100, "mime": "image/png"}, b"image"

    calls = []

    def judge(kind, instruction, data, schema, images):
        calls.append((data, images))
        atom_id = next(iter(data["atoms"]))
        branches = schema["properties"]["assessments"]["properties"][atom_id]["anyOf"]
        for branch in branches:
            region_schema = branch["properties"]["regions"]["items"]
            assert region_schema["properties"]["image"]["enum"] == ["P1"]
        verdict = {"verdict": "supported", "reason": "Visible", "regions": [
            {"image": "P1", "x0": 1, "y0": 1, "x1": 500, "y1": 500, "detail": "Shape"}]}
        result = {"assessments": {atom_id: verdict}}
        validate(result, schema)
        return result

    atoms = [{"atom_id": "C1.1", "claim_id": "C1", "text": "A", "pages": ["page-a"]},
             {"atom_id": "C2.1", "claim_id": "C2", "text": "B", "pages": ["page-b"]}]
    result = evidence_blind.evidence(judge, Pages(), {"question_id": "q", "question": "Q"}, atoms)
    assert result["pass"]
    assert [a["regions"][0]["page_id"] for a in result["atoms"]] == ["page-a", "page-b"]
    assert len(calls) == 2

    def wrong_image(kind, instruction, data, schema, images):
        atom_id = next(iter(data["atoms"]))
        return {"assessments": {atom_id: {"verdict": "supported", "reason": "Visible", "regions": [
            {"image": "P2", "x0": 1, "y0": 1, "x1": 500, "y1": 500, "detail": "Shape"}]}}}

    with pytest.raises(JudgeFailure):
        evidence_blind.evidence(wrong_image, Pages(), {"question_id": "q", "question": "Q"}, atoms)


@pytest.mark.parametrize("verdict", ["supported", "contradicted", "unsupported", "unreadable"])
def test_boxes_and_verdict_must_agree_on_wire_and_locally(verdict):
    from jsonschema import Draft202012Validator

    schema = evidence_blind.assessment_schema(["P1", "P2"])
    remote = Draft202012Validator(schema)
    region = {"image": "P1", "x0": 10, "x1": 60, "y0": 45, "y1": 70, "detail": "Shape"}
    for regions in ([], [region], [region, {**region, "image": "P2"}]):
        item = {"verdict": verdict, "regions": regions, "reason": "Synthetic example"}
        valid = bool(regions) == (verdict in {"supported", "contradicted"})
        assert remote.is_valid(item) == valid
        if valid:
            validate(item, schema)
        else:
            with pytest.raises(JudgeFailure):
                validate(item, schema)
