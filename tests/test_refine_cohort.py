import pytest

from agent.harness.loop import public_question
from infra.refine.cohort import RESERVED, partition


def pair(i, family):
    return [
        {
            "question_id": f"{i}-{r}",
            "question": f"{i} {r}",
            "seed_id": i,
            "audience": r,
            "family_id": family,
            "verification_id": i,
            "statement_ids": [str(i)],
            "split": "dev",
            "answerable": True,
            "evidence": [{"image_sha256": str(i), "page_id": f"doc{i}_p001"}],
        }
        for r in ("expert", "patient")
    ]


def test_projection_and_groups():
    data = partition(pair(1, "first") + pair(2, min(RESERVED)))
    assert [len(g) for g in data.values()] == [2, 2]
    assert set(public_question(data["work"][0])) == {"question", "question_id", "audience"}


@pytest.mark.parametrize(
    "bad",
    [
        {"seed_id": 1},
        {"question_id": "1-expert"},
        {"split": "test"},
        {"verification_id": 1},
        {"statement_ids": ["1"]},
        {"question": " 1   EXPERT "},
        {"audience": "expert"},
        {"evidence": [{"image_sha256": "1", "page_id": "other_p012"}]},
        {"evidence": [{"image_sha256": "2", "page_id": "doc1_p003"}]},
    ],
)
def test_separation(bad):
    items = pair(1, "first") + pair(2, min(RESERVED))
    items[-1].update(bad)
    with pytest.raises(ValueError):
        partition(items)
