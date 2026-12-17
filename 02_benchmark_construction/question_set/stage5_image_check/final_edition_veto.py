"""S6 · Stage 5 · Unanswerable questions: veto any absence contradicted by a hit in the final corpus edition.

This additional check has no power to reinstate exclusions, create a new gap,
or change an image-review anchor.
"""

import json
from pathlib import Path

from step1.s6_question_set.stage5_image_check.unanswerable_check import DB, ORIGINAL, build, probe
from step1.s6_question_set.stage5_image_check.read import ensure
from core.record import ROOT, sha

AREA = ROOT / "build/astra-native-v1"  # was corpus.native.prepare.AREA


def check_edition(eligible, ledger, inputs):
    install = AREA / "installed.json"
    bind = json.loads(install.read_bytes())
    ensure(bind["active_sha256"] == sha(DB), "wrong OCR edition")
    archive = ROOT / "runs" / bind["publication_run"]
    ensure(
        archive.resolve().parent == ROOT / "runs" and sha(archive / "corpus.sqlite") == sha(DB),
        "unbound published database",
    )
    inputs.update([DB, install, ORIGINAL, archive / "manifest.json", Path(__file__)])
    registry, by_hash = build()
    readings = []
    retained = []
    for r in eligible:
        if r["answerable"]:
            retained.append(r)
            continue
        ensure(r["task_type"] == "gap_out_of_corpus", "a new paired-negative audit is required")
        audit = ledger[r["seed_id"]]
        source = ROOT / "runs" / audit["verification_run"]
        scan = source / r["seed_id"] / "scan.json"
        summary = json.loads((source / "manifest.json").read_bytes())
        ensure(
            sha(scan) == summary["outputs_sha256"][str(scan.relative_to(source))],
            "changed original gap scan",
        )
        inputs.add(scan)
        first = json.loads(scan.read_bytes())
        concepts = {k: sorted(v) for k, v in first["terms"].items()}
        ensure(
            first["target_pages"] == 0
            and concepts["target"]
            and [by_hash[k]["page_id"] for k in first["controls"]] == audit["negative_controls"].split(","),
            "unbound negative-control audit",
        )
        current = probe(registry, concepts)
        readings.append(
            {
                "seed_id": r["seed_id"],
                "retained": current["target_pages"] == 0,
                "registered_controls": first["controls"],
                "rescan": current,
            }
        )
        if current["target_pages"]:
            audit["decision"] = "new_edition_hit"
        else:
            retained.append(r)
    return retained, readings
