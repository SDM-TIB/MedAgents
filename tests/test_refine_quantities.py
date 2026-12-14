from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from infra.refine import quantities


def test_location_is_limited_to_cited_pages_and_keeps_possible_format_changes():
    page = SimpleNamespace(
        label=lambda: "Update 2025 to 2020 document",
        content_md="Cost 1800",
        doc_id="book",
        page_num=14,
    )
    docs = SimpleNamespace(read=Mock(return_value={"19", "2025"}))
    assert quantities.locate({"19", "2020", "2025", "1,800", "3.4"}, [page], docs) == {
        "pdf_text": 2,
        "document_label": 1,
        "possible_thousands_separator": 1,
        "unlocated": 1,
    }
    docs.read.assert_called_once_with("book", 14)
    assert quantities.locate({"0,123", "1,2"}, [], docs) == {"unlocated": 2}
    assert quantities.locate(set(), [], docs) == {}


def test_missing_citation_is_not_a_pass_and_keeps_its_denominator():
    claims = [{"text": "On 45 and 23", "pages": []}]
    checks = [{"numbers_absent_from_ocr": 1}]
    q = {"question": "For 45"}
    quantities.enrich(q, claims, checks, {}.get, quantities.Sources())
    assert quantities.summary([{"checks": checks}, {"checks": []}]) == {
        "answers_with_unlocated_value": 1,
        "number_locations_by_claim": {"unlocated": 1},
    }
    with pytest.raises(ValueError):
        quantities.enrich(q, claims, [{"numbers_absent_from_ocr": 2}], {}.get, quantities.Sources())
