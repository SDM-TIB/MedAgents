"""S4 · Skill comparison · Prespecified paired comparisons and the fixed-evidence writing test."""

from __future__ import annotations

import os
import random
from collections import Counter

from study_support.s1_judge.judge import JudgeFailure
from study_support.s1_judge.parallel import Pool, protect_segment, settings
from study_support.s1_judge.transport import registration, routes
from study_support.s2_levels import audience, decision, meaning
from study_support.s3_scoring import stats
from study_support.s3_scoring.core import (
    CONFIG,
    DIGEST,
    ROOT,
    canonical,
    checked_run,
    derive_seed,
    digest,
    loads,
    prior_run,
    read,
    require,
    reserve_test,
    rows,
    run,
    sha,
    string,
    validate_test_plan,
    write,
    write_rows,
)


def _matched_arms(left, right):
    if not (
        left.get("skill_arm") == "without"
        and left.get("skill_selection") == "none"
        and left.get("skill") is None
        and right.get("skill_arm") == "with"
        and right.get("skill_selection") == "model"
    ):
        return False
    if not string(left.get("question_id")) or left["question_id"] != right.get("question_id"):
        return False
    if not string(left.get("model")) or left["model"] != right.get("model"):
        return False
    if left.get("skills_loaded") or any(
        left.get(k) != right.get(k)
        for k in (
            "model_id",
            "model_family",
            "model_revision",
            "harness",
            "audience",
            "language",
            "packet_sha256",
            "source_run_id",
            "source_record_sha256",
            "stage",
            "images",
        )
    ):
        return False
    # A failed writer may exit before the native harness reports a model name.
    if left.get("model_reported") != right.get("model_reported") and not any(
        row.get("status") == "error" and not row.get("model_reported") for row in (left, right)
    ):
        return False
    return left.get("stage", "render") == "render"


def fixed_inputs(left, right):
    """Only matching packets can qualify for a preference judgment."""
    if not _matched_arms(left, right) or any(
        arm.get("error_type") == "source_not_completed" for arm in (left, right)
    ):
        return False
    # Native render records always emit both fields after freezing a packet.
    # Standalone exports may omit both, as specified by P4.
    has_source = "stage" in left or "source_run_id" in left or "source_run_id" in right
    if has_source and not string(left.get("source_run_id")):
        return False
    hashes = ["claims_sha256", "evidence_sha256"]
    if "stage" in left or "packet_sha256" in left or "packet_sha256" in right:
        hashes.append("packet_sha256")
    return all(
        string(left.get(k)) and DIGEST.fullmatch(left[k]) and left[k] == right.get(k) for k in hashes
    )


def _no_packet(row):
    """The harness emits a canonical empty claim list and a null evidence digest before freeze."""
    return (
        row.get("status") == "error"
        and row.get("claims") == []
        and row.get("claims_sha256") == digest(b"[]")
        and "evidence_sha256" in row
        and row["evidence_sha256"] is None
        and "packet_sha256" not in row
        and "answer" not in row
    )


def _source_error(source, left, right, pair):
    """Recompute eligibility from the original row, even when both writers claim a valid packet."""
    from step3.s3_agent_loop.loop import render_blocker

    source_hash = digest(canonical(source).encode())
    require(
        source.get("skill_arm") == "without"
        and source.get("skill_selection") == "none"
        and source.get("skills_loaded") == []
        and source.get("skill") is None
        and source.get("claims_sha256") == digest(canonical(source.get("claims")).encode())
        and all(
            arm.get("source_run_id") == source["run_id"]
            and arm.get("source_record_sha256") == source_hash
            and (
                not source.get("model_reported")
                or not arm.get("model_reported")
                or arm["model_reported"] == source["model_reported"]
            )
            for arm in (left, right)
        ),
        "Unverified S3 source",
    )
    answered = source.get("status") == "answered"
    if source.get("status") == "error":
        require(
            string(source.get("error_type"))
            and source["error_type"] != "source_not_completed"
            and _no_packet(source),
            "Unverified S3 failure",
        )
    else:
        # S3 hashes image identities and text hashes. The packet also binds the
        # delivered bytes, so compare evidence digests only between renders.
        evidence = source.get("evidence_sha256")
        require(
            source.get("status") in ("answered", "insufficient")
            and source.get("error_type") is None
            and isinstance(source.get("claims"), list)
            and bool(source["claims"]) == answered
            and "evidence_sha256" in source
            and source.get("parse_status") in ("ok", "ok_fence_stripped"),
            "Unverified S3 result",
        )
        cited = {p for claim in source["claims"] for p in claim["pages"]}
        require(
            (string(evidence) and DIGEST.fullmatch(evidence) if cited else evidence is None)
            and all(
                isinstance(source.get(k), list) and set(source[k]) <= cited
                for k in ("pages_unknown", "pages_unseen")
            ),
            "Unverified S3 citations",
        )
    reason = render_blocker(source)
    if not reason:
        require(
            fixed_inputs(left, right)
            and all("source_error_type" not in arm for arm in (left, right))
            and (answered or left["evidence_sha256"] == digest(b"[]"))
            and left["claims_sha256"] == source["claims_sha256"],
            "Unverified native packet or mismatched S3 claims",
        )
        return None

    require(
        _matched_arms(left, right)
        and all(_no_packet(row) for row in (left, right))
        and all(
            arm.get("error_type") == "source_not_completed"
            and arm.get("source_error_type") == reason
            and arm.get("skill") is None
            and arm.get("skills_loaded") == []
            and arm.get("raw_output") == ""
            and arm.get("prompt_images") == arm.get("tool_calls") == 0
            and not any(
                arm.get(k) for k in ("usage", "parse_status", "foreign_tool_calls", "images_delivered")
            )
            for arm in (left, right)
        )
        and all(row.get("status") == "error" and row.get("correct") is False for row in pair),
        "Unverified propagation of research failure",
    )
    return reason


def _check_render_trace(path, manifest, row):
    """Cross-check even identical arm digests against the sealed, pre-write input record."""
    from step3.s3_agent_loop.config import safe_id

    relative = f"traces/{safe_id(row['question_id'])}.jsonl"
    trace = path.parent / relative
    require(
        row.get("trace") == relative
        and trace.is_file()
        and not trace.is_symlink()
        and trace.resolve().is_relative_to(path.parent.resolve())
        and sha(trace) == manifest["outputs_sha256"].get(relative),
        "Missing or changed native render trace",
    )
    with trace.open(encoding="utf-8") as stream:
        start = loads(stream.readline())
    require(
        isinstance(start, dict)
        and start.get("type") == "run_start"
        and start.get("source") == "loop"
        and start.get("images") is True
        and all(
            start.get(k) == row.get(k)
            for k in (
                "run_id",
                "question_id",
                "stage",
                "source_record_sha256",
                "claims_sha256",
                "evidence_sha256",
                "packet_sha256",
            )
        ),
        "Render inputs differ from the pre-write trace",
    )


def _check_native_run(path, records, mode, sources, qs, question_hash):
    """Bind each unique row to its batch and to the corresponding research record."""
    manifest = read(path.with_name("manifest.json"))
    run_id = manifest.get("run_id")
    require(
        string(run_id)
        and manifest.get("state") == "completed"
        and manifest.get("skills_mode") == mode
        and manifest.get("images") is True
        and manifest["benchmark"]["sha256"] == question_hash
        and manifest.get("outputs_sha256", {}).get("responses.jsonl") == sha(path),
        "Unverified native run or changed responses",
    )
    for qid, row in records.items():
        require(
            row.get("question_id") == qid
            and row.get("run_id") == run_id
            and row.get("stage") == manifest["stage"]
            and row.get("images") is True
            and row.get("audience") == qs[qid]["audience"]
            and all(
                string(row.get(k)) and row[k] == sources[qid].get(k)
                for k in ("model", "model_family", "model_id", "harness")
            ),
            "Missing or mismatched native row",
        )
        if row["stage"] == "render" and "packet_sha256" in row:
            _check_render_trace(path, manifest, row)
    return run_id


def prepare_preferences(question_path, paths, pairs, *, expected_source=None):
    """Check all native joins before any preference request, including in the synthetic check."""
    qs = decision.questions(question_path)
    require(sorted(x["question_id"] for x, _ in pairs) == sorted(qs), "Unmatched paired questions")
    (left, _, left_audit), (right, _, right_audit) = [decision.responses(path, qs) for path in paths]
    failures = {}
    try:
        research = [meaning.research_inputs(path) for path in paths]
    except (OSError, KeyError, TypeError) as exc:
        raise ValueError("Missing or malformed native source proof") from exc
    native = (
        any(research)
        or expected_source is not None
        or any(
            row.get("stage") == "render" or row.get("error_type") == "source_not_completed"
            for arm in (left, right)
            for row in arm.values()
        )
    )
    if native:
        require(all(research) and research[0][0] == research[1][0], "Missing or different S3 sources")
        source_path = research[0][0]
        if expected_source is not None:
            require(source_path == expected_source.resolve(), "Unexpected S3 source")
        sources, _, audit = decision.responses(source_path, qs)
        require(not (audit or left_audit or right_audit), "Ambiguous native response IDs")
        question_hash = sha(question_path)
        run_ids = {
            _check_native_run(source_path, sources, "off", sources, qs, question_hash),
            _check_native_run(paths[0], left, "off", sources, qs, question_hash),
            _check_native_run(paths[1], right, "auto", sources, qs, question_hash),
        }
        require(len(run_ids) == 3, "Duplicate research or render run ID")
        for x, y in pairs:
            qid = x["question_id"]
            require(
                all(
                    row[k] == qs[qid][k]
                    for row in (x, y)
                    for k in ("question_id", "family_id", "audience", "answerable")
                ),
                "Mismatched paired scores",
            )
            error = _source_error(sources[qid], left[qid], right[qid], (x, y))
            if error is not None:
                failures[qid] = error

    def evaluate_one(index, judge):
        pair = pairs[index]
        item = judge_pair(qs, left, right, pair, judge)
        if item["question_id"] in failures:
            require(item["reason"] == "unverified_pair", "A failed source cannot supply a packet")
            item.update(reason="source_not_completed", source_error_type=failures[item["question_id"]])
        return item

    return evaluate_one


def judge_pair(qs, left, right, pair, judge):
    x, y = pair
    qid = x["question_id"]
    a, b = left[qid], right[qid]
    eligible = fixed_inputs(a, b)
    flip = bool(random.Random(derive_seed("pair", qid)).getrandbits(1))
    item = {
        "question_id": qid,
        "family_id": x["family_id"],
        "audience": x["audience"],
        "answerable": x["answerable"],
        "equal_input_protocol": eligible,
        "candidate_side": "A" if flip else "B",
        "preference": None,
        "reason": None,
        "skill_correct": audience.skill_correct(x["audience"], b) is True,
        "routing": audience.routing(x["audience"], b),
        "judgment": None,
        "judge_task": None,
    }
    if not eligible:
        item["reason"] = "unverified_pair"
    elif not x["answerable"]:
        item["reason"] = "gap"
    elif x["status"] != "answered" or y["status"] != "answered":
        item["reason"] = "missing_answer"
    else:
        item["judge_task"] = judge.tasks
        try:
            first, second = (b, a) if flip else (a, b)
            result = audience.preference(judge, qs[qid], first, second)
            item["judgment"] = result
            pref = result["preference"]
            if pref == "unassessable":
                item["reason"] = pref
            elif pref == "tie":
                item["preference"] = 0.5
            else:
                item["preference"] = float(pref == item["candidate_side"])
        except JudgeFailure as exc:
            item["reason"] = "judge_error/" + str(exc)
    return item


def noninferiority(pairs, ratings, *, complete=True, **kwargs):
    """A positive signal requires all paired inputs, complete assessment and adequate variation."""
    delta = stats.paired(pairs, **kwargs)
    margin = CONFIG["noninferiority_margin"]
    reasons = []
    if not complete or any(
        any(layer != "audience" for layer in row["judge_errors"]) for pair in pairs for row in pair
    ):
        reasons.append("incomplete_audit")
    if len(ratings) != len(pairs) or any(not item["equal_input_protocol"] for item in ratings):
        reasons.append("unverified_inputs")
    if delta["families"] < CONFIG["minimum_families"]:
        reasons.append("few_families")
    if delta["degenerate"] or not delta["ci95"]:
        reasons.append("uninformative_interval")
    conclusion = (
        "inconclusive"
        if reasons
        else ("criterion_met" if delta["ci95"][0] > -margin else "criterion_not_met")
    )
    return {"delta": delta, "margin": margin, "result": conclusion, "limitations": reasons}


def skill_summary(pairs, ratings, *, complete=True, **kwargs):
    failures = Counter(r["source_error_type"] for r in ratings if r["reason"] == "source_not_completed")
    result = {
        "source_not_completed_all_questions": sum(failures.values()),
        "source_errors_all_questions": dict(sorted(failures.items())),
    }
    for group in ("all", "patient", "expert"):
        subset = [
            (x, y) for x, y in pairs if x["answerable"] and (group == "all" or x["audience"] == group)
        ]
        selected = [r for r in ratings if r["answerable"] and (group == "all" or r["audience"] == group)]
        values = [(r["family_id"], r["preference"]) for r in selected if r["preference"] is not None]
        result[group] = {
            "noninferiority": noninferiority(subset, selected, complete=complete, **kwargs),
            "candidate_preference": stats.bootstrap(values, **kwargs),
            "coverage": len(values) / len(selected) if selected else None,
            "routing": dict(sorted(Counter(r["routing"] for r in selected).items())),
            "unverified_pairs": sum(r["reason"] == "unverified_pair" for r in selected),
            "source_not_completed": sum(r["reason"] == "source_not_completed" for r in selected),
            "wins": sum(v == 1 for _, v in values),
            "ties": sum(v == 0.5 for _, v in values),
            "losses": sum(v == 0 for _, v in values),
            "unrated": dict(sorted(Counter(r["reason"] for r in selected if r["reason"]).items())),
            "skill_correct_observed": stats.bootstrap(
                [
                    (r["family_id"], int(r["skill_correct"]))
                    for r in selected
                    if r["routing"] != "unobservable"
                ],
                **kwargs,
            ),
            "skill_correct": stats.bootstrap(
                [(r["family_id"], int(r["skill_correct"])) for r in selected], **kwargs
            ),
        }
    result["both_audiences_meet_criterion"] = all(
        result[g]["noninferiority"]["result"] == "criterion_met" for g in ("expert", "patient")
    )
    return result


@protect_segment
def compare(args):
    replay = getattr(args, "replay", None)
    resume = getattr(args, "resume", None)
    if replay or resume:
        params, inputs = prior_run(
            replay or resume,
            "compare",
            bool(resume),
            provider=getattr(args, "provider", None),
            workers=getattr(args, "workers", None),
        )
        folders = [ROOT / "runs" / params[k] for k in ("baseline", "candidate")]
    else:
        folders = [args.baseline.resolve(), args.candidate.resolve()]
        require(folders[0] != folders[1], "Select two distinct runs")
        params = {
            "baseline": folders[0].name,
            "candidate": folders[1].name,
            "skills": args.skills,
            "arm": args.arm,
            "max_calls": args.max_calls,
        }
        params["provider"] = args.provider
        params["plan"] = os.path.relpath(args.plan, ROOT) if args.plan else None
        inputs = []
        if args.skills:
            require(args.live and args.max_calls, "Skill comparison requires --live and --max-calls")
        else:
            require(not args.live and args.max_calls is None, "Ordinary comparisons are entirely local")
    # Read only run headers to determine the registered comparison before touching test contents.
    manifests = [read(f / "manifest.json") for f in folders]
    headers = [m["parameters"] for m in manifests]
    split = headers[0]["split"]
    require(split == headers[1]["split"], "Different evaluation splits")
    source = headers[0]["judge_provider"]
    fallback = headers[0]["judge_fallback"]
    for key in ("questions", "pages", "judge"):
        require(headers[0][key] == headers[1][key], "Changed question set, catalogue or judge")
    for h in headers:
        routes(h)
        require(
            (source, fallback) == (h["judge_provider"], h["judge_fallback"]),
            "Compared arms need the same registered judge and contingency",
        )
    if replay or resume:
        require(
            (source, fallback) == (params["judge_provider"], params["judge_fallback"]),
            "Different judge registration",
        )
    else:
        require(params["provider"] in (None, source), "Comparison must start on its registered route")
        params.update(registration(source, fallback))
        params.update(settings(source, args.workers, params["max_calls"], live=args.skills))
        params["split"] = split
        if split == "test":
            _, plan_hash, registered = validate_test_plan(args.plan, provider=source)
            require(
                registered["judge_fallback"] == fallback
                and all(
                    h.get("plan")
                    and m["inputs_sha256"].get(h["plan"]) == plan_hash
                    and sha(ROOT / h["plan"]) == plan_hash
                    for m, h in zip(manifests, headers, strict=True)
                ),
                "Test plan does not match score runs",
            )
            reserve_test(
                args.plan,
                args.arm,
                "compare",
                {"baseline": headers[0]["arm"], "candidate": headers[1]["arm"], "skills": args.skills},
                provider=source,
            )
            inputs.append(args.plan)
        else:
            require(not args.plan and not args.arm, "Test options are unavailable on development")
    for f in folders:
        checked_run(f, "score")
    for folder in folders:
        inputs.extend([folder / "manifest.json", folder / "scores.jsonl", folder / "summary.json"])
    with run("replay" if replay else "compare", inputs, params) as folder:
        pairs = stats.pair_rows(*(rows(f / "scores.jsonl") for f in folders))
        summary = stats.comparison(pairs)
        summary["route_sensitivity"] = stats.paired_route_sensitivity(pairs, source)
        summary["arm_judge_switches"] = {
            arm: h["judge_switch"] for arm, h in zip(("baseline", "candidate"), headers, strict=True)
        }
        original_summaries = [read(f / "summary.json") for f in folders]
        summary["complete_judgments"] = all(item["complete_judgments"] for item in original_summaries)
        summary["human_calibration"] = "pending"
        write_rows(
            folder / "deltas.jsonl",
            [
                {
                    **{k: x[k] for k in ("question_id", "family_id", "audience", "answerable")},
                    "baseline_route": x["judge_group"],
                    "candidate_route": y["judge_group"],
                    "baseline": x["correct"],
                    "candidate": y["correct"],
                    "delta": int(y["correct"]) - int(x["correct"]),
                }
                for x, y in pairs
            ],
        )
        if params["skills"]:
            evaluate_one = prepare_preferences(
                ROOT / headers[0]["questions"], [ROOT / h["responses"] for h in headers], pairs
            )

            ratings, judgments = Pool(folder, params, len(pairs), replay or resume, bool(replay)).run(
                evaluate_one
            )
            write_rows(folder / "preferences.jsonl", ratings)
            clean = not any(s["response_audit_entries"] for s in original_summaries)
            summary["skills"] = skill_summary(pairs, ratings, complete=clean)
            summary["preference_route_sensitivity"] = stats.route_sensitivity(
                [r for r in ratings if r["answerable"]], source, field="preference"
            )
            summary.update(judgments)
            if any((r["reason"] or "").startswith("judge_error/") for r in ratings):
                summary["complete_judgments"] = False
        else:
            write_rows(folder / "raw.jsonl", [])
        write(folder / "summary.json", summary)
        if replay:
            names = ["deltas.jsonl", "summary.json", "raw.jsonl"] + (
                ["preferences.jsonl"] if params["skills"] else []
            )
            for name in names:
                require(
                    (replay / name).read_bytes() == (folder / name).read_bytes(),
                    "Replay differs from original",
                )
        print(canonical(summary["correct_delta"]))
    return folder
