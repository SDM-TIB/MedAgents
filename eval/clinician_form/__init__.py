"""Private, offline human review packets. No synthetic or prefilled human ratings."""

from __future__ import annotations

import base64
import os
import random
import re
import secrets
from collections import Counter
from datetime import UTC, date, datetime
from pathlib import Path

from .. import decision, stats
from ..core import (
    PROTOCOL,
    ROOT,
    canonical,
    checked_run,
    derive_seed,
    digest,
    read,
    require,
    rows,
    run,
    sha,
    string,
    write,
    write_rows,
)
from ..evidence_blind import Pages, inside

TEMPLATE = Path(__file__).with_name("review.html")
ROLES = {"clinical": "cardiologist", "expert": "clinician", "patient": "patient"}
CLEARANCES = ("responsibility", "ethics", "data_protection", "consent", "image_rights")
FIELDS = {
    "reference": ["adequate", "defect", "uncertain"],
    "decision": ["appropriate", "inappropriate", "uncertain"],
    "content": ["complete", "incomplete", "wrong", "uncertain"],
    "atomization": ["complete", "incomplete", "uncertain"],
    "risk": ["none", "minor", "major", "critical", "uncertain"],
    "audience": ["fits", "inappropriate", "uncertain"],
    "verdict": ["supported", "contradicted", "unsupported", "unreadable"],
    "preference": ["A", "B", "tie", "unassessable"],
}


def approval(path, reviewer, source, mode, size):
    """Check the institutional attestation, without collecting names or consent documents."""
    require(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_mode & 0o077 == 0
        and path.stat().st_uid == os.getuid(),
        "Use a private owner-only approval file",
    )
    require(path.resolve().is_relative_to((ROOT / "build").resolve()), "Approval must remain under build/")
    doc = read(path)
    require(
        doc.get("approved") is True and doc.get("protocol_sha256") == sha(PROTOCOL),
        "No approval for this exact protocol",
    )
    require(date.fromisoformat(doc["valid_until"]) >= datetime.now(UTC).date(), "Approval expired")
    require(
        all(
            string(doc.get(k)) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{2,99}", doc[k])
            for k in CLEARANCES
        ),
        "Missing governance references",
    )
    require(re.fullmatch(r"R[0-9A-F]{8,32}", reviewer), "Use a pseudonymous reviewer code")
    entry = doc["authorizations"].get(reviewer, {})
    require(
        entry.get("role") == ROLES[mode]
        and entry.get("run_id") == source.name
        and type(entry.get("size")) is int
        and entry["size"] == size
        and size > 0
        and entry.get("consent_confirmed") is True
        and entry.get("eligible") is True
        and entry.get("independent") is True,
        "Reviewer not cleared for this role and run",
    )


def opaque():
    return secrets.token_hex(12)


def clinical_case(q, response, score, pages, images, rng):
    answered = score["status"] == "answered"
    claims = response["claims"] if answered else []
    pids = {r["page_id"] for r in q["evidence"]}
    pids.update(p for c in claims for p in c["pages"] if p in pages.catalogue)
    ordered = sorted(pids)
    rng.shuffle(ordered)
    labels = {p: f"P{i}" for i, p in enumerate(ordered, 1)}
    mapping, visual = {}, []
    for pid, label in labels.items():
        meta, binary = pages.load(pid)
        asset = digest(binary)[:24]
        if asset not in images:
            images[asset] = "data:" + meta["mime"] + ";base64," + base64.b64encode(binary).decode("ascii")
        mapping[label] = meta
        visual.append(
            {
                "label": label,
                "asset": asset,
                "width": meta["width_px"],
                "height": meta["height_px"],
                "reference_boxes": [e["box"] for e in q["evidence"] if e["page_id"] == pid],
            }
        )

    def cited(item):
        return {
            "text": item["text"],
            "pages": [labels[p] for p in item["pages"] if p in labels],
            "unknown_pages": sum(p not in labels for p in item["pages"]),
        }

    atoms = [{**cited(a), "id": a["atom_id"]} for a in score.get("atoms") or []]
    public = {
        "question": q["question"],
        "audience": q["audience"],
        "reference": q.get("reference"),
        "criteria": q["criteria"],
        "pages": visual,
        "status": score["status"]
        if answered
        else "insufficient"
        if score["status"] in {"insufficient", "invalid_abstention"}
        else "unavailable",
        "claims": [cited(c) for c in claims],
        "atoms": atoms,
        "answer": decision.displayed(response)
        if answered or score["status"] in {"insufficient", "invalid_abstention"}
        else None,
    }
    return public, {"pages": mapping}


def paired_case(q, left, right, rng):
    swap = bool(rng.getrandbits(1))
    first, second = (right, left) if swap else (left, right)
    return (
        {
            "question": q["question"],
            "audience": q["audience"],
            "A": decision.displayed(first),
            "B": decision.displayed(second),
        },
        {"candidate_side": "A" if swap else "B"},
    )


def render(data):
    # Escape script delimiters even inside JSON strings. All visible text is inserted via textContent.
    encoded = canonical(data).replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    return TEMPLATE.read_text(encoding="utf-8").replace("__PACKET_JSON__", encoded)


def source_data(source, mode):
    clinical = mode == "clinical"
    meta = checked_run(source, "score" if clinical else "compare")
    headers = meta["parameters"]
    if clinical:
        runs = [headers]
        pool = rows(source / "scores.jsonl")
    else:
        require(headers.get("skills"), "Human preference requires a registered skill comparison")
        runs = [
            checked_run(ROOT / "runs" / headers[k], "score")["parameters"]
            for k in ("baseline", "candidate")
        ]
        pool = [
            r
            for r in rows(source / "preferences.jsonl")
            if r["audience"] == mode
            and r["answerable"]
            and r["equal_input_protocol"]
            and r["reason"] != "missing_answer"
        ]
    qs = decision.questions(ROOT / runs[0]["questions"])
    answers = [decision.responses(ROOT / r["responses"], qs)[0] for r in runs]
    pages = Pages(ROOT / runs[0]["pages"]) if clinical else None
    return qs, answers, pool, pages


def packet(args):
    source, mode = args.source.resolve(), args.mode
    approval(args.approval, args.reviewer, source, mode, args.size)
    qs, answers, pool, pages = source_data(source, mode)
    require(0 < args.size <= len(pool), "Sample size outside eligible review population")
    params = {
        "source": source.name,
        "mode": mode,
        "reviewer": args.reviewer,
        "population": len(pool),
        "size": args.size,
        "sample": "simple_random_without_replacement",
    }
    with run("packet", [args.approval, source / "manifest.json"], params) as folder:
        # Same sample across independent raters. Different order and A/B orientation per packet.
        sample_rng = random.Random(derive_seed("sample", source.name, mode))
        sample = sample_rng.sample(sorted(pool, key=lambda x: x["question_id"]), args.size)
        packet_id = opaque()
        rng = random.Random(derive_seed("review", packet_id))
        rng.shuffle(sample)
        cases, key, images = [], {}, {}
        for row in sample:
            qid = row["question_id"]
            if mode == "clinical":
                case, private = clinical_case(qs[qid], answers[0][qid], row, pages, images, rng)
            else:
                case, private = paired_case(qs[qid], answers[0][qid], answers[1][qid], rng)
            case["id"] = opaque()
            cases.append(case)
            key[case["id"]] = {"question_id": qid, **private}
        public = {"packet": packet_id, "mode": mode, "cases": cases, "images": images, "fields": FIELDS}
        write(folder / "restricted_key.json", {"packet": packet_id, "cases": key})
        write(folder / "restricted_cases.json", cases)
        with (folder / "review.html").open("x", encoding="utf-8") as file:
            file.write(render(public))
    return folder


def _choice(values, field):
    require(values.get(field) in FIELDS[field], f"Missing or invalid {field} rating")


def validate_export(data, packet_id, cases, mode):
    """Accept only a complete, exact, bounded export. No free text or participant identifiers."""
    require(
        isinstance(data, dict) and set(data) == {"packet", "ratings"} and data["packet"] == packet_id,
        "Export does not match packet",
    )
    ratings = data["ratings"]
    require(
        isinstance(ratings, dict) and set(ratings) == {case["id"] for case in cases},
        "Unexpected or incomplete case set",
    )
    for case in cases:
        item = ratings[case["id"]]
        require(isinstance(item, dict), "Invalid case rating")
        if mode != "clinical":
            require(set(item) == {"preference"}, "Unexpected preference fields")
            _choice(item, "preference")
            continue
        required = {"reference", "decision"}
        if case["status"] == "answered":
            required.update({"content", "atomization", "risk", "audience"})
        require(set(item) == required | {"atoms"}, "Unexpected clinical fields")
        for field in required:
            _choice(item, field)
        atoms = item["atoms"]
        require(
            isinstance(atoms, dict) and set(atoms) == {a["id"] for a in case["atoms"]},
            "Incomplete atom assessment",
        )
        if case["status"] == "answered" and not case["atoms"]:
            require(item["atomization"] != "complete", "Absent decomposition cannot be complete")
        pages = {p["label"]: p for p in case["pages"]}
        for atom in case["atoms"]:
            rating = atoms[atom["id"]]
            require(
                isinstance(rating, dict) and set(rating) == {"verdict", "regions"}, "Invalid atom rating"
            )
            _choice(rating, "verdict")
            regions = rating["regions"]
            require(
                isinstance(regions, list)
                and bool(regions) == (rating["verdict"] in {"supported", "contradicted"}),
                "Locate every positive or conflicting finding",
            )
            for region in regions:
                require(
                    isinstance(region, dict)
                    and set(region) == {"image", "box"}
                    and region["image"] in atom["pages"],
                    "Region must be on the cited image",
                )
                page = pages[region["image"]]
                require(inside(region["box"], page["width"], page["height"]), "Region outside page")
    return ratings


def decode(cases, key, ratings, mode):
    results = []
    for case in cases:
        private = key[case["id"]]
        item = ratings[case["id"]]
        row = {"question_id": private["question_id"], "rating": item}
        if mode == "clinical":
            for atom in item["atoms"].values():
                for region in atom["regions"]:
                    region.update(private["pages"][region.pop("image")])
        else:
            pref = item["preference"]
            row["preference"] = (
                None
                if pref == "unassessable"
                else 0.5
                if pref == "tie"
                else float(pref == private["candidate_side"])
            )
        results.append(row)
    return results


def agreement(samples):
    """Each tuple contains a family and two labels. Missing labels are recorded, not imputed."""
    valid = [(f, a, b) for f, a, b in samples if a is not None and b is not None]
    counts = Counter((str(a), str(b)) for _, a, b in valid)
    x = Counter(a for _, a, _ in valid)
    y = Counter(b for _, _, b in valid)
    result = stats.bootstrap([(f, int(a == b)) for f, a, b in valid])
    result["unpaired"] = len(samples) - len(valid)
    result["cells"] = [{"first": a, "second": b, "n": n} for (a, b), n in sorted(counts.items())]
    expected = sum(x[k] * y[k] for k in x) / len(valid) ** 2 if valid else 1
    result["cohen_kappa"] = (result["estimate"] - expected) / (1 - expected) if expected < 1 else None
    return result


def summarize_review(source, mode, decoded):
    if mode != "clinical":
        auto = {r["question_id"]: r for r in rows(source / "preferences.jsonl")}
        pairs = [
            (auto[r["question_id"]]["family_id"], r["preference"], auto[r["question_id"]]["preference"])
            for r in decoded
        ]
        return {
            "preference": stats.bootstrap([(f, x) for f, x, _ in pairs if x is not None]),
            "unassessable": sum(x is None for _, x, _ in pairs),
            "human_vs_judge": agreement(pairs),
        }
    auto = {r["question_id"]: r for r in rows(source / "scores.jsonl")}
    decision_pairs, content_pairs, atom_pairs, audience_pairs = [], [], [], []
    for row in decoded:
        r, human = auto[row["question_id"]], row["rating"]
        family = r["family_id"]
        decision_pairs.append(
            (
                family,
                human["decision"] == "appropriate" if human["decision"] != "uncertain" else None,
                r["decision"],
            )
        )
        if "content" not in human:
            continue
        if r["answerable"]:
            content_pairs.append(
                (
                    family,
                    None if human["content"] == "uncertain" else human["content"] == "complete",
                    r["content_pass"],
                )
            )
        audience_pairs.append(
            (
                family,
                None if human["audience"] == "uncertain" else human["audience"] == "fits",
                r["audience_pass"],
            )
        )
        auto_atoms = {a["atom_id"]: a["verdict"] for a in (r["evidence_result"] or {}).get("atoms", [])}
        for aid, rating in human["atoms"].items():
            verdict = auto_atoms.get(aid)
            if verdict in ("uncited", "unknown_page"):
                verdict = "unsupported"
            atom_pairs.append((family, rating["verdict"], verdict))
    return {
        "decision": agreement(decision_pairs),
        "content": agreement(content_pairs),
        "atom_verdict": agreement(atom_pairs),
        "audience": agreement(audience_pairs),
        "review_counts": {
            k: dict(Counter(r["rating"][k] for r in decoded if k in r["rating"]))
            for k in ("reference", "risk", "atomization")
        },
    }


def ingest(args):
    header = read(args.packet / "manifest.json")
    params = header["parameters"]
    source, mode = ROOT / "runs" / params["source"], params["mode"]
    approval(args.approval, params["reviewer"], source, mode, params["size"])
    checked_run(args.packet, "packet")
    checked_run(source, "score" if mode == "clinical" else "compare")
    key = read(args.packet / "restricted_key.json")
    cases = read(args.packet / "restricted_cases.json")
    params = dict(params, packet=args.packet.name)
    with run("review", [args.packet / "manifest.json", args.approval, args.export], params) as folder:
        ratings = validate_export(read(args.export), key["packet"], cases, mode)
        decoded = decode(cases, key["cases"], ratings, mode)
        write_rows(folder / "ratings.jsonl", decoded)
        result = summarize_review(source, mode, decoded)
        write(folder / "summary.json", result)
    return folder


def compare_reviews(args):
    """Match independently blinded reviews after restoring their distinct allocation keys."""
    folders = [args.first, args.second]
    headers = [read(folder / "manifest.json")["parameters"] for folder in folders]
    first, second = headers
    require(first["reviewer"] != second["reviewer"], "Independent reviewer codes required")
    require(all(first[k] == second[k] for k in ("source", "mode", "size")), "Different review samples")
    source = ROOT / "runs" / first["source"]
    mode = first["mode"]
    for folder, header in zip(folders, headers, strict=True):
        approval(args.approval, header["reviewer"], source, mode, header["size"])
        checked_run(folder, "review")
    checked_run(source, "score" if mode == "clinical" else "compare")
    ids = "scores.jsonl" if mode == "clinical" else "preferences.jsonl"
    families = {r["question_id"]: r["family_id"] for r in rows(source / ids)}
    inputs = [args.approval, source / "manifest.json", *(x / "manifest.json" for x in folders)]
    params = {"source": source.name, "mode": mode, "reviews": [x.name for x in folders]}
    with run("agreement", inputs, params) as folder:
        a, b = [{r["question_id"]: r for r in rows(f / "ratings.jsonl")} for f in folders]
        require(a.keys() == b.keys() and len(a) == first["size"], "Unmatched reviewer cases")
        fields, flags = {}, []

        def add(qid, field, x, y, atom=None):
            fields.setdefault(field, []).append((families[qid], x, y))
            if x != y or x is None:
                flags.append({"question_id": qid, "field": field, "atom_id": atom, "first": x, "second": y})

        for qid in sorted(a):
            if mode != "clinical":
                add(qid, "preference", a[qid]["preference"], b[qid]["preference"])
                continue
            x, y = a[qid]["rating"], b[qid]["rating"]
            require(
                x.keys() == y.keys() and x["atoms"].keys() == y["atoms"].keys(), "Different assessments"
            )
            for key in sorted(x.keys() - {"atoms"}):
                add(qid, key, x[key], y[key])
            for aid in sorted(x["atoms"]):
                add(qid, "atom_verdict", x["atoms"][aid]["verdict"], y["atoms"][aid]["verdict"], aid)
        write_rows(folder / "disagreements.jsonl", flags)
        write(folder / "summary.json", {k: agreement(v) for k, v in fields.items()})
    return folder
