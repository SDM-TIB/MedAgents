"""Fictional page access, duplicated renderings and response-to-indicator binding."""

import json
from itertools import product

import pytest

from eval.core import sha
from infra import citation_sources as sources
from paper import citation_audit

CATALOGUE = {"p1": "a", "p2": "b", "p3": "a"}
OWNER = {"question_id": "q", "run_id": "example"}
SEARCH = {
    **OWNER,
    "type": "tool_result",
    "source": "tools",
    "name": "search_corpus",
    "status": "ok",
    "page_ids": ["p1"],
}
READ = {**SEARCH, "name": "read_page", "page_id": "p2", "image_sha256": "b", "neighbors_returned": ["p3"]}
ANSWER = {**OWNER, "status": "answered", "claims": [{"text": "Blue.", "pages": ["p1"]}]}
FINAL = {**ANSWER, "type": "final", "source": "loop"}


def test_only_lookup_results_count_as_exposure():
    failed = dict(SEARCH, status="refused", page_ids=["p3"])
    assert sources.exposed_pages([failed, SEARCH, READ, FINAL], ANSWER, CATALOGUE) == {"p1", "p2"}


@pytest.mark.parametrize(
    "events",
    [
        [dict(SEARCH, question_id="other"), FINAL],
        [dict(SEARCH, run_id="unexpected"), FINAL],
        [dict(SEARCH, page_ids=["missing"]), FINAL],
        [dict(READ, image_sha256="wrong"), FINAL],
        [dict(READ, page_id="absent"), FINAL],
        [FINAL, READ],
        [FINAL, FINAL],
        [dict(FINAL, claims=[])],
        [SEARCH],
    ],
)
def test_broken_trace_is_rejected(events):
    with pytest.raises(ValueError):
        sources.exposed_pages(events, ANSWER, CATALOGUE)


def test_claim_coverage_and_duplicate_image_are_separate():
    response = {"claims": [{"pages": ["p3"]}, {"pages": []}]}
    row = sources.reconstruct(response, "answered", {"p1"}, CATALOGUE, {"p3"})
    assert row["all_images"] and row["extra"] and not row["all_pages"]
    row = sources.reconstruct(response, "answered", {"p3"}, CATALOGUE, {"p3"})
    assert row["all_pages"] and not row["exact"]


def test_cross_check_all_small_sets_and_non_answers():
    choices = ([], ["p1"], ["p3"], ["p1", "p2"], ["p1", "absent"])
    for first, second, status in product(choices, choices, ("answered", "error", "insufficient")):
        for exposed in (set(), {"p1"}, {"p1", "p2", "p3"}):
            answer = {
                "claims": [{"pages": first}, {"pages": second}],
                "pages_unseen": sorted(set(first + second) - exposed),
            }
            for target in ({"p1"}, {"p2"}, {"p1", "p3"}, {"p1", "p2"}):
                result = sources.reconstruct(answer, status, target, CATALOGUE, exposed)
                assert result == citation_audit.indicators({"status": status}, answer, target, CATALOGUE)


def test_rebuild_from_source_files_and_reject_corruption(tmp_path):
    base = tmp_path / "example"
    (base / "traces").mkdir(parents=True)
    trace = base / "traces/one.jsonl"
    trace.write_text("\n".join(map(json.dumps, [SEARCH, FINAL])) + "\n")
    answers = base / "responses.jsonl"
    manifest = base / "manifest.json"
    score = tmp_path / "scores.jsonl"
    identity = {"question_id": "q", "answerable": True, "family_id": "f", "audience": "expert"}
    score.write_text(json.dumps({**identity, "status": "answered"}) + "\n")
    reported = {
        "q": {
            **identity,
            "exact": True,
            "any_page": True,
            "all_pages": True,
            "all_images": True,
            "extra": False,
            "invalid": False,
            "cited": True,
        }
    }

    def save_answer(unseen):
        answers.write_text(
            json.dumps({**ANSWER, "model": "sample", "trace": "traces/one.jsonl", "pages_unseen": unseen})
            + "\n"
        )
        manifest.write_text(
            json.dumps(
                {
                    "state": "completed",
                    "run_id": "example",
                    "outputs_sha256": {"traces/one.jsonl": sha(trace), "responses.jsonl": sha(answers)},
                }
            )
        )

    def verify():
        return sources.check_arm(score, answers, reported, {"q": {"p1"}}, CATALOGUE)

    save_answer([])
    assert verify() == {"traces": 1, "rows": 1, "answerable_status": {"answered": 1}}
    reported["q"]["any_page"] = False
    with pytest.raises(ValueError, match="Indicator differs"):
        verify()
    reported["q"]["any_page"] = True
    save_answer(["p1"])
    with pytest.raises(ValueError, match="unseen"):
        verify()
    save_answer([])
    trace.write_text(trace.read_text() + "\n")
    with pytest.raises(ValueError, match="changed input"):
        verify()


def test_never_silently_collapse_duplicate_responses(tmp_path):
    path = tmp_path / "duplicates.jsonl"
    path.write_text((json.dumps(ANSWER) + "\n") * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        sources.by_question(path)
