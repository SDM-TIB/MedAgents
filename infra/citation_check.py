"""Independent offline recomputation of the exploratory citation diagnostics.

Input is one or more finished ``runs/*-citation-audit-*`` folders as written by ``citation_audit.py``.
Per folder the check opens only ``manifest.json``, ``start.json``, the per-arm diagnostic rows
(``<arm>.jsonl``), ``summary.json`` and the registered plan (``plan.json`` and ``manifest.json`` of the
``citation-design`` run that the audit manifest binds by SHA-256). It never opens questions, answers,
scores, references or the catalogue, writes nothing and shares no code with the evaluation packages.

    python3 infra/citation_check.py runs/<UTC>-citation-audit-<id> [more folders ...]

Exit status: 0 agreement, 1 reported statistics deviate, 2 input rejected as inconsistent.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

METRICS = ("exact", "any_page", "all_pages", "all_images", "extra", "invalid", "cited")
IDENTITY = ("question_id", "family_id", "answerable", "audience")
AUDIENCES = ("expert", "patient")
ARMS = 10  # two generators at S0, S1, S2, S3 and S3 without images
CONTRASTS = 9  # registered non-writing candidate-minus-baseline contrasts
PAIRED = ("baseline", "candidate", "improved", "worsened")
UNKNOWN = object()  # expected value that the published rows cannot determine

# (premise, consequence, required value). The reference page set of a row is never empty, so these
# follow from the indicator definitions for every row, whatever the answer was.
IMPLICATIONS = (
    ("exact", "any_page", True),
    ("exact", "all_pages", True),
    ("exact", "all_images", True),
    ("exact", "cited", True),
    ("exact", "extra", False),
    ("exact", "invalid", False),
    ("all_pages", "any_page", True),
    ("all_pages", "all_images", True),
    ("any_page", "cited", True),
    ("all_images", "cited", True),
    ("extra", "cited", True),
)

LIMITS = (
    (
        "The indicators themselves are taken as published. Whether a row matches the stored answer and the "
        "reference pages is not rechecked, because that needs answers, references and the catalogue."
    ),
    (
        "'exact' additionally requires at least one citation per claim. That condition is not part of the "
        "rows, so only the necessary implications of 'exact' are checked, not its sufficiency."
    ),
    (
        "Completeness is checked across arms and against the summary, not against the benchmark. Use "
        "--expect-questions to pin the registered number of answerable formulations."
    ),
    (
        "The hashes bind the files to manifest.json of the same folder. A consistently rewritten folder is "
        "only detectable against an externally recorded value (--expect-manifest-sha256)."
    ),
    (
        "The bootstrap follows the same registered procedure (seed, replicates, whole families, type 7 "
        "percentiles). It confirms the arithmetic and determinism, not the choice of method."
    ),
)


class Findings:
    """Collected problems. 'input' rejects the folder, 'statistic' marks a deviating reported value."""

    def __init__(self):
        self.items = []

    def add(self, kind, message):
        self.items.append((kind, message))

    def status(self):
        kinds = {kind for kind, _ in self.items}
        return 2 if "input" in kinds else 1 if kinds else 0


def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _constant(name):
    raise ValueError(f"invalid JSON constant {name}")


def loads(text):
    return json.loads(text, object_pairs_hook=_unique, parse_constant=_constant)


def load(path, found):
    """Return the JSON object in a file, or None after recording why it is unusable."""
    try:
        data = loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        found.add("input", f"{Path(path).name}: unreadable ({error})")
        return None
    if not isinstance(data, dict):
        found.add("input", f"{Path(path).name}: not a JSON object")
        return None
    return data


def percentile(ordered, p):
    """Linear interpolation between adjacent order statistics (type 7)."""
    at = (len(ordered) - 1) * p
    lo, hi = math.floor(at), math.ceil(at)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (at - lo)


def bootstrap(values, seed, replicates, minimum_families=None):
    """Whole-family percentile interval for (family, value) rows, as registered for the diagnostics."""
    groups = {}
    for family, value in values:
        groups.setdefault(family, []).append(value)
    units = [(math.fsum(groups[family]), len(groups[family])) for family in sorted(groups)]
    n, families = sum(size for _, size in units), len(units)
    result = {
        "estimate": math.fsum(total for total, _ in units) / n if n else None,
        "n": n,
        "families": families,
        "ci95": None,
        "replicates": 0,
        "seed": seed,
        "descriptive_only": True,
        "degenerate": None,
    }
    if families < 2:
        return result
    rng = random.Random(seed)
    draws = []
    for _ in range(replicates):
        sample = rng.choices(units, k=families)
        draws.append(math.fsum(total for total, _ in sample) / sum(size for _, size in sample))
    draws.sort()
    lo, hi = percentile(draws, 0.025), percentile(draws, 0.975)
    if lo == hi:
        descriptive = True
    elif minimum_families is None:
        descriptive = UNKNOWN  # depends on a threshold that the published files do not contain
    else:
        descriptive = families < minimum_families
    result.update(ci95=[lo, hi], replicates=replicates, degenerate=lo == hi, descriptive_only=descriptive)
    return result


def paired(baseline, candidate, seed, replicates, minimum_families=None):
    """Candidate minus baseline on 'exact', one difference per question, families resampled whole."""
    pairs = [(baseline[qid], candidate[qid]) for qid in sorted(baseline)]
    data = [(x["family_id"], int(y["exact"]) - int(x["exact"])) for x, y in pairs]
    result = bootstrap(data, seed, replicates, minimum_families)
    result.update(
        baseline=sum(int(x["exact"]) for x, _ in pairs),
        candidate=sum(int(y["exact"]) for _, y in pairs),
        improved=sum(value == 1 for _, value in data),
        worsened=sum(value == -1 for _, value in data),
    )
    return result


def compare(path, reported, expected, found):
    """Strict comparison. 3.0 is not 3 and true is not 1, floats must agree to the last bit."""
    if expected is UNKNOWN:
        if type(reported) is not bool:
            found.add("statistic", f"{path}: expected a boolean, reported {reported!r}")
    elif isinstance(expected, dict):
        if not isinstance(reported, dict) or reported.keys() != expected.keys():
            keys = sorted(reported) if isinstance(reported, dict) else reported
            found.add("statistic", f"{path}: expected the keys {sorted(expected)}, reported {keys!r}")
            return
        for key in expected:
            compare(f"{path}.{key}", reported[key], expected[key], found)
    elif isinstance(expected, list):
        if not isinstance(reported, list) or len(reported) != len(expected):
            found.add("statistic", f"{path}: recomputed {expected!r}, reported {reported!r}")
            return
        for index, value in enumerate(expected):
            compare(f"{path}[{index}]", reported[index], value, found)
    elif type(reported) is not type(expected) or reported != expected:
        found.add("statistic", f"{path}: recomputed {expected!r}, reported {reported!r}")


def check_plan(plan, found):
    """The registered roles: ten arms and nine contrasts between them."""
    arms, contrasts = plan.get("arms"), plan.get("contrasts")
    ok = True
    if (
        not isinstance(arms, list)
        or not all(isinstance(arm, str) and arm for arm in arms)
        or len(arms) != ARMS
        or arms != sorted(set(arms))
    ):
        found.add("input", f"plan.json: expected {ARMS} distinct sorted arms, found {arms!r}")
        ok = False
    if not isinstance(contrasts, dict) or len(contrasts) != CONTRASTS:
        size = len(contrasts) if isinstance(contrasts, dict) else None
        found.add("input", f"plan.json: expected {CONTRASTS} contrasts, found {size}")
        return False
    roles = set()
    for key, pair in contrasts.items():
        base, cand = (pair.get(k) for k in ("baseline", "candidate")) if isinstance(pair, dict) else (0, 0)
        if not ok or base not in arms or cand not in arms or base == cand or pair.get("skills"):
            found.add("input", f"plan.json: contrast {key!r} is not a non-writing pair of registered arms")
            ok = False
        elif (base, cand) in roles or (cand, base) in roles:
            found.add("input", f"plan.json: contrast {key!r} repeats another pair")
            ok = False
        else:
            roles.add((base, cand))
    if (
        type(plan.get("seed")) is not int
        or type(plan.get("replicates")) is not int
        or plan["replicates"] < 2
    ):
        found.add("input", "plan.json: seed or replicate count is not a usable integer")
        ok = False
    return ok


def check_binding(folder, plan_folder, expected_sha, found):
    """Verify the run record and the registered plan it binds. Returns (manifest, plan) or None."""
    if not folder.is_dir() or "-citation-audit-" not in folder.name:
        found.add("input", "not a citation-audit run folder")
        return None
    manifest_sha = sha(folder / "manifest.json") if (folder / "manifest.json").is_file() else None
    if expected_sha is not None and manifest_sha != expected_sha:
        found.add("input", f"manifest.json: SHA-256 {manifest_sha} differs from the expected value")
    manifest = load(folder / "manifest.json", found)
    if manifest is None:
        return None
    outputs, inputs = manifest.get("outputs_sha256"), manifest.get("inputs_sha256")
    if not isinstance(outputs, dict) or not isinstance(inputs, dict):
        found.add("input", "manifest.json: missing hash tables")
        return None
    if manifest.get("run_id") != folder.name or manifest.get("abort") is not None:
        found.add("input", "manifest.json: run identifier differs from the folder or the run aborted")
    params = manifest.get("parameters")
    if (
        not isinstance(params, dict)
        or params.get("phase") not in ("dev", "test")
        or params != {"phase": params["phase"], "selection": False, "exploratory": True}
    ):
        found.add("input", f"manifest.json: unexpected parameters {params!r}")

    # Every file of the folder is bound, nothing else is present.
    entries = list(folder.rglob("*"))
    present = {p.relative_to(folder).as_posix() for p in entries}
    if any(p.is_symlink() or p.is_dir() for p in entries):
        found.add("input", "the folder contains symbolic links or subfolders")
    if present != outputs.keys() | {"manifest.json"}:
        odd = sorted(present ^ (outputs.keys() | {"manifest.json"}))
        found.add("input", f"files and manifest outputs differ: {odd}")
    for name, digest in sorted(outputs.items()):
        path = folder / name
        if path.is_file() and not path.is_symlink() and sha(path) != digest:
            found.add("input", f"{name}: content differs from the manifest hash")
    start = load(folder / "start.json", found) if (folder / "start.json").is_file() else None
    if start is not None and any(manifest.get(key, UNKNOWN) != value for key, value in start.items()):
        found.add("input", "start.json and manifest.json disagree")

    # The registered plan, located through the single bound citation-design input.
    keys = [k for k in inputs if k.endswith("/plan.json") and "-citation-design-" in Path(k).parent.name]
    if len(keys) != 1:
        found.add("input", f"manifest.json: expected one bound citation plan, found {len(keys)}")
        return None
    design = Path(keys[0]).parent
    located = Path(plan_folder) if plan_folder else folder.resolve().parent.parent / design
    if located.name != design.name or not (located / "plan.json").is_file():
        found.add("input", f"registered plan {design.name} not found at {located} (see --plan)")
        return None
    if sha(located / "plan.json") != inputs[keys[0]]:
        found.add("input", "plan.json: content differs from the hash bound by the audit")
    plan = load(located / "plan.json", found)
    registration = load(located / "manifest.json", found)
    if plan is None or registration is None:
        return None
    if (
        registration.get("run_id") != located.name
        or registration.get("abort") is not None
        or (registration.get("outputs_sha256") or {}).get("plan.json") != inputs[keys[0]]
        or inputs.get((design / "manifest.json").as_posix()) != sha(located / "manifest.json")
    ):
        found.add("input", "the plan registration is unfinished or not the one bound by the audit")
    try:
        late = datetime.fromisoformat(registration["finished"]) > datetime.fromisoformat(
            manifest["started"]
        )
    except (KeyError, TypeError, ValueError):
        late = True
    if late:
        found.add("input", "the plan was not registered before the audit started")
    if manifest.get("seed") != plan.get("seed"):
        found.add("input", "manifest.json: seed differs from the registered plan")
    for role in ("code", "statistics"):
        if plan.get(role) not in inputs.values():
            found.add("input", f"the registered {role} hash is not among the audit inputs")
    arms = plan.get("arms")
    files = {f"{arm}.jsonl" for arm in arms} if isinstance(arms, list) else set()
    if outputs.keys() != files | {"start.json", "summary.json"}:
        found.add("input", "the output files are not exactly one row file per registered arm")
    if not check_plan(plan, found):
        return None
    return manifest, plan


def read_rows(path, arm, found):
    """Diagnostic rows of one arm by question. None if the file cannot be paired safely."""
    by_id, usable = {}, True
    try:
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, ValueError) as error:
        found.add("input", f"{arm}: unreadable ({error})")
        return None
    for number, line in enumerate(lines, 1):
        where = f"{arm} line {number}"
        try:
            row = loads(line)
        except ValueError as error:
            found.add("input", f"{where}: invalid JSON ({error})")
            usable = False
            continue
        if not isinstance(row, dict) or set(row) != set(IDENTITY + METRICS):
            found.add("input", f"{where}: unexpected fields")
            usable = False
            continue
        if (
            not all(isinstance(row[key], str) and row[key] for key in ("question_id", "family_id"))
            or row["answerable"] is not True
            or row["audience"] not in AUDIENCES
            or not all(type(row[metric]) is bool for metric in METRICS)
        ):
            found.add("input", f"{where}: invalid identity or non-boolean indicator")
            usable = False
            continue
        for premise, consequence, value in IMPLICATIONS:
            if row[premise] and row[consequence] is not value:
                found.add("input", f"{where}: {premise} requires {consequence}={str(value).lower()}")
        if row["question_id"] in by_id:
            found.add("input", f"{where}: duplicated case")
            usable = False
        by_id[row["question_id"]] = row
    if not by_id:
        found.add("input", f"{arm}: no rows")
        return None
    return by_id if usable else None


def check_pairing(data, found):
    """All arms must hold the same cases with the same family and audience."""
    first, ok = next(iter(data)), True
    reference = {qid: (row["family_id"], row["audience"]) for qid, row in data[first].items()}
    for arm, rows in data.items():
        missing, extra = sorted(reference.keys() - rows.keys()), sorted(rows.keys() - reference.keys())
        if missing or extra:
            found.add(
                "input", f"{arm}: {len(missing)} missing and {len(extra)} extra cases relative to {first}"
            )
        changed = sum(
            q in reference and (r["family_id"], r["audience"]) != reference[q] for q, r in rows.items()
        )
        if changed:
            found.add("input", f"{arm}: {changed} cases differ in family or audience from {first}")
        ok = ok and not (missing or extra or changed)
    if {audience for _, audience in reference.values()} != set(AUDIENCES):
        found.add("input", "not both reader formulations are present")
    return reference, ok


def check_flags(path, reported, found):
    """Without the threshold only the logic of 'descriptive_only' can be checked."""
    improper = isinstance(reported, dict) and reported.get("degenerate") is not False
    if improper and reported.get("descriptive_only") is not True:
        found.add("statistic", f"{path}.descriptive_only: must be true without a proper interval")


def check(folder, *, plan_folder=None, minimum_families=None, expect_questions=None, expected_sha=None):
    """Verify one audit folder. Returns (findings, facts for the report)."""
    found, facts = Findings(), {"folder": str(folder)}
    folder = Path(folder)
    bound = check_binding(folder, plan_folder, expected_sha, found)
    if (folder / "manifest.json").is_file():
        facts["manifest_sha256"] = sha(folder / "manifest.json")
    if bound is None:
        return found, facts
    manifest, plan = bound
    facts.update(phase=(manifest.get("parameters") or {}).get("phase"), commit=manifest.get("commit"))
    seed, replicates = plan["seed"], plan["replicates"]
    facts.update(seed=seed, replicates=replicates)

    data = {arm: read_rows(folder / f"{arm}.jsonl", arm, found) for arm in plan["arms"]}
    summary = load(folder / "summary.json", found)
    if summary is None or any(rows is None for rows in data.values()):
        return found, facts
    reference, matched = check_pairing(data, found)
    facts.update(
        questions=len(reference),
        families=len({family for family, _ in reference.values()}),
        audiences=dict(sorted(Counter(audience for _, audience in reference.values()).items())),
    )
    if expect_questions is not None and len(reference) != expect_questions:
        found.add("input", f"{len(reference)} cases per arm, expected {expect_questions}")
    if not matched:
        return found, facts  # no recomputation on unpaired rows

    if set(summary) != {"arms", "contrasts"}:
        found.add("statistic", f"summary.json: unexpected sections {sorted(summary)}")
        return found, facts
    arms, contrasts = {}, {}
    for arm, rows in data.items():
        ordered = [rows[qid] for qid in rows]
        arms[arm] = {metric: sum(row[metric] for row in ordered) for metric in METRICS}
        values = [(row["family_id"], int(row["exact"])) for row in ordered]
        arms[arm]["interval"] = bootstrap(values, seed, replicates, minimum_families)
    for key, pair in plan["contrasts"].items():
        contrasts[key] = paired(
            data[pair["baseline"]], data[pair["candidate"]], seed, replicates, minimum_families
        )
    compare("arms", summary["arms"], arms, found)
    compare("contrasts", summary["contrasts"], contrasts, found)

    # 'descriptive_only' depends only on the family count once an interval is not degenerate.
    intervals = (
        {
            f"arms.{k}.interval": (v.get("interval") if isinstance(v, dict) else None)
            for k, v in summary["arms"].items()
        }
        if isinstance(summary["arms"], dict)
        else {}
    )
    if isinstance(summary["contrasts"], dict):
        intervals.update({f"contrasts.{k}": v for k, v in summary["contrasts"].items()})
    proper = set()
    for path, reported in intervals.items():
        check_flags(path, reported, found)
        if isinstance(reported, dict) and reported.get("degenerate") is False:
            proper.add(reported.get("descriptive_only"))
    if len(proper) > 1:
        found.add("statistic", "descriptive_only differs between proper intervals with equal family counts")
    facts.update(arms=arms, contrasts=contrasts, threshold_checked=minimum_families is not None)
    return found, facts


def number(value):
    return "none" if value is None else f"{value:.4f}"


def report(found, facts, stream=sys.stdout):
    print(f"\n{facts['folder']}", file=stream)
    for key in (
        "manifest_sha256",
        "phase",
        "commit",
        "seed",
        "replicates",
        "questions",
        "families",
        "audiences",
    ):
        if key in facts:
            print(f"  {key}: {facts[key]}", file=stream)
    for arm, values in facts.get("arms", {}).items():
        interval = values["interval"]
        ci = interval["ci95"] or [None, None]
        counts = " ".join(f"{metric}={values[metric]}" for metric in METRICS)
        print(
            f"  arm {arm}: {counts} | exact {number(interval['estimate'])} "
            f"[{number(ci[0])}, {number(ci[1])}]",
            file=stream,
        )
    for key, values in facts.get("contrasts", {}).items():
        ci = values["ci95"] or [None, None]
        print(
            f"  contrast {key}: {values['candidate']}-{values['baseline']} of {values['n']}, "
            f"+{values['improved']}/-{values['worsened']} | {number(values['estimate'])} "
            f"[{number(ci[0])}, {number(ci[1])}]",
            file=stream,
        )
    if "arms" in facts and not facts["threshold_checked"]:
        print("  note: descriptive_only checked for consistency only (no --minimum-families)", file=stream)
    for kind, message in found.items:
        print(f"  {kind.upper()}: {message}", file=stream)
    verdict = ("AGREEMENT", "DEVIATION", "REJECTED")[found.status()]
    recomputed = "all reported values recomputed" if "arms" in facts else "statistics not recomputed"
    print(f"  result: {verdict} ({len(found.items)} findings, {recomputed})", file=stream)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("folders", nargs="+", type=Path, help="finished citation-audit run folders")
    parser.add_argument(
        "--plan", type=Path, help="citation-design folder if it is not beside the audit run"
    )
    parser.add_argument("--minimum-families", type=int, help="threshold behind 'descriptive_only'")
    parser.add_argument("--expect-questions", type=int, help="registered number of answerable formulations")
    parser.add_argument(
        "--expect-manifest-sha256",
        action="append",
        default=[],
        metavar="SHA",
        help="externally recorded manifest hash, once per folder in the same order",
    )
    args = parser.parse_args(argv)
    if args.expect_manifest_sha256 and len(args.expect_manifest_sha256) != len(args.folders):
        parser.error("give --expect-manifest-sha256 once per folder or not at all")
    if len({folder.resolve() for folder in args.folders}) != len(args.folders):
        parser.error("the same folder was given twice")
    status = 0
    for index, folder in enumerate(args.folders):
        pinned = args.expect_manifest_sha256[index] if args.expect_manifest_sha256 else None
        found, facts = check(
            folder,
            plan_folder=args.plan,
            minimum_families=args.minimum_families,
            expect_questions=args.expect_questions,
            expected_sha=pinned,
        )
        report(found, facts)
        status = max(status, found.status())
    print("\nScope limits:")
    for limit in LIMITS:
        print(f"  - {limit}")
    return status


if __name__ == "__main__":
    sys.exit(main())
