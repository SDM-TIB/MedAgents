"""Check the evidence join against tiny, invented answers. No private input or model."""

import csv
import json
from collections import Counter

import pytest

from eval import core
from infra import evidence_check as check
from paper.provenance import CHAIN, CHAIN_COLUMNS
from retrieval.records import digest, read, write, write_rows

SCORE = "eval-score-example"
GENERATOR = "cc-example"
QUESTION = "question-one"


@pytest.fixture
def example():
    region = {
        "page_id": "page",
        "doc_id": "doc",
        "image_sha256": "a" * 64,
        "source_sha256": "b" * 64,
        "page_num": 1,
        "source_page_num": 9,
        "printed_page": "S-37",
        "width_px": 101,
        "height_px": 57,
        "box_1000": [10, 10, 500, 500],
        "box": [1, 0, 51, 29],
    }
    page = {k: str(v) for k, v in region.items() if not k.startswith("box")}
    answer = {"question_id": QUESTION, "claims": [{"pages": ["page"]}, {"pages": ["unknown"]}]}
    atoms = [
        {"atom_id": "C1.1", "claim_id": "C1", "pages": ["page"], "text": "first"},
        {"atom_id": "C2.1", "claim_id": "C2", "pages": ["unknown"], "text": "second"},
        {"atom_id": "U.1", "claim_id": "U", "pages": [], "text": "other"},
    ]
    judgments = [
        {**atoms[0], "verdict": "supported", "missing_pages": [], "regions": [region]},
        {**atoms[1], "verdict": "unknown_page", "missing_pages": ["unknown"], "regions": []},
        {**atoms[2], "verdict": "uncited", "missing_pages": [], "regions": []},
    ]
    score = {
        "question_id": QUESTION,
        "family_id": "one",
        "strict": False,
        "atoms": atoms,
        "evidence_result": {"atoms": judgments},
    }
    return answer, score, {"page": page}


def test_distinguish_claims_unlinked_and_missing(example):
    counts = Counter()
    links = list(check.join_question(SCORE, QUESTION, *example, counts))
    assert len(links) == 3
    assert links[0][-1] == "[1,0,51,29]"
    assert links[1][:6] == (SCORE, QUESTION, "C2", "C2.1", "unknown_page", "unknown")
    assert links[2][2:6] == ("U", "U.1", "uncited", "")
    assert counts["different_source_position"] == counts["regions"] == counts["unlinked_atoms"] == 1
    assert counts["without_region"] == 2
    assert not list(check.join_question(SCORE, QUESTION, {}, {"evidence_result": None}, {}, counts))
    assert counts["assignments"] == 2 and counts["with_evidence_result"] == 1


@pytest.mark.parametrize(
    ("field", "changed"),
    [
        ("page_num", 9),
        ("source_page_num", 1),
        ("printed_page", "1"),
        ("image_sha256", "d" * 64),
        ("doc_id", "elsewhere"),
        ("source_sha256", "e" * 64),
        ("width_px", 102),
        ("height_px", 56),
        ("page_id", "uncited"),
        ("box", [1, 0, 50, 29]),
        ("box", [True, 0, 51, 29]),
        ("box_1000", [0, 0, 1000, 1000]),
    ],
)
def test_bad_locations(example, field, changed):
    example[1]["evidence_result"]["atoms"][0]["regions"][0][field] = changed
    with pytest.raises(ValueError):
        list(check.join_question(SCORE, QUESTION, *example, Counter()))


@pytest.mark.parametrize(
    "problem", ["answer", "missing", "extra", "claim", "atom", "region", "unlinked", "repeated"]
)
def test_bad_assignment(example, problem):
    answer, score, _ = example
    judged = score["evidence_result"]["atoms"]
    if problem == "answer":
        answer["claims"].reverse()
    elif problem == "missing":
        judged[1]["missing_pages"] = []
    elif problem == "extra":
        judged[0]["missing_pages"] = ["unknown"]
    elif problem == "claim":
        judged[0]["claim_id"] = "C2"
    elif problem == "atom":
        judged[0]["text"] = "changed"
    elif problem == "region":
        judged[0]["regions"] = []
    elif problem == "unlinked":
        score["atoms"][2]["pages"] = judged[2]["pages"] = ["page"]
    else:
        judged.append(judged[0])
    with pytest.raises(ValueError):
        list(check.join_question(SCORE, QUESTION, *example, Counter()))


@pytest.fixture
def archive(tmp_path, example):
    answer, score, pages = example
    generation = tmp_path / "runs" / GENERATOR
    evaluator = tmp_path / "runs" / SCORE
    output = tmp_path / "build" / "tables"
    for folder in (generation, evaluator, output, tmp_path / "corpus"):
        folder.mkdir(parents=True)
    responses = generation / "responses.jsonl"
    scores = evaluator / "scores.jsonl"
    write_rows(responses, [answer])
    write_rows(scores, [score])
    for name in ("pages", "documents"):
        (tmp_path / "corpus" / f"{name}.tsv").write_text(f"{name}\n")
    sources = [responses, tmp_path / "corpus/pages.tsv", tmp_path / "corpus/documents.tsv"]
    manifest = evaluator / "manifest.json"
    write(
        manifest,
        {
            "run_id": SCORE,
            "abort": None,
            "parameters": {"responses": str(responses.relative_to(tmp_path))},
            "inputs_sha256": {str(p.relative_to(tmp_path)): digest(p) for p in sources},
            "outputs_sha256": {"scores.jsonl": digest(scores)},
        },
    )
    chain = output / CHAIN
    with chain.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CHAIN_COLUMNS, delimiter="\t")
        writer.writeheader()
        for atom in score["evidence_result"]["atoms"]:
            row = {k: atom[k] for k in ("atom_id", "claim_id", "verdict")}
            if atom["regions"]:
                row.update({k: pages["page"][k] for k in check.IDENTITY})
                row["box"] = "[1,0,51,29]"
            writer.writerow(
                {**row, "run_id": SCORE, "question_id": QUESTION, "cited_pages": " ".join(atom["pages"])}
            )
    cell = {
        "row": "open",
        "column": "Strict",
        "text": "0",
        "value": 0,
        "sources": [{"file": "summary.json", "run_id": SCORE, "pointer": "/strict"}],
        "questions": {"run_id": SCORE, "file": "scores.jsonl", "subset": "all", "field": "strict"},
    }
    meta = {
        "tables": {"test": {"cells": [cell], "columns": ["Strict"]}},
        "outputs_sha256": {CHAIN: digest(chain)},
        "runs": {
            SCORE: {
                "kind": "score",
                "generation": {"run_id": GENERATOR},
                "manifest_sha256": digest(manifest),
                "files_sha256": {"scores.jsonl": digest(scores)},
            }
        },
    }
    write(output / "provenance.json", meta)
    return tmp_path, output, meta, pages


def test_private_chain_and_cli_trace(archive, monkeypatch):
    root, folder, meta, _ = archive
    monkeypatch.setattr(core, "ROOT", root)
    assert check.check_chain(*archive)["chain_rows"] == 3
    cells = meta["tables"]["test"]["cells"]
    trace = check.trace_row((folder, "test", "open", cells))
    assert trace["sourced_cells"] == trace["rows_with_sample"] == trace["cells_with_contributions"] == 1


@pytest.mark.parametrize(
    "name",
    [
        "corpus/pages.tsv",
        "corpus/documents.tsv",
        f"runs/{SCORE}/manifest.json",
        f"runs/{SCORE}/scores.jsonl",
        f"runs/{GENERATOR}/responses.jsonl",
        f"build/tables/{CHAIN}",
    ],
)
def test_changed_artifacts_fail(archive, name):
    path = archive[0] / name
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        check.check_chain(*archive)


@pytest.mark.parametrize("change", ["add", "omit", "field", "substitute"])
def test_inconsistent_chain_after_redigest(archive, change):
    _, folder, meta, _ = archive
    path = folder / CHAIN
    rows = path.read_text().splitlines()
    if change == "add":
        rows.append(rows[1])
    elif change == "omit":
        rows.pop(-1)
    elif change == "field":
        rows[1] = rows[1].replace("S-37", "S-38")
    else:
        rows[-1] = rows[-2]
    path.write_text("\n".join(rows) + "\n")
    meta["outputs_sha256"][CHAIN] = digest(path)
    with pytest.raises(ValueError, match="Printed chain"):
        check.check_chain(*archive)


def test_reject_cross_run_path(archive):
    archive[2]["runs"][SCORE]["generation"]["run_id"] = "../other"
    with pytest.raises(ValueError, match="identifier"):
        check.check_chain(*archive)


def test_changed_output_is_not_trusted_even_if_trace_is_still_available(archive, monkeypatch):
    root, folder, meta, _ = archive
    monkeypatch.setattr(core, "ROOT", root)
    cells = meta["tables"]["test"]["cells"]
    stored = read(folder / "provenance.json")
    stored["tables"]["test"]["cells"][0]["text"] = "1"
    (folder / "provenance.json").write_text(json.dumps(stored))
    with pytest.raises(ValueError, match="sourced cell"):
        check.trace_row((folder, "test", "open", cells))


@pytest.mark.parametrize("workers", [0, 9])
def test_worker_limits_precede_file_access(tmp_path, workers):
    with pytest.raises(ValueError, match="workers"):
        check.audit(tmp_path / "missing", tmp_path / "missing", workers)
