"""S5 · Scoring · Bridge from this repository to the study's stored evaluation runs.

Every study score and comparison run hashed the evaluator under its study paths (eval/…).
This repository moved the same code into study_support/ and step4/s2_skill_comparison/ and changed
paths, imports and comments (see protocols/DEVIATIONS.md). protocols/P5-study-map.tsv records,
per file, the current path and digest next to the study path and digest. The study digests
come from the byte-identical study locks protocols/P5.sha256, P5-v2.sha256 and P4.sha256.
The scores of the two writing arms also hashed three files of the answer system (WRITING).
`core.checked_run` accepts a stored study run only through this map, and the map is valid
only while protocols/P5-repo.sha256 seals it and every current file still matches it.

Columns: path, sha256, study_path, study_sha256. "-" marks a file that exists on one side only.
Regenerate after any code change: python -m study_support.s3_scoring.study_map
"""

from __future__ import annotations

import csv
import os
import re

from study_support.s3_scoring import core

MAP = "protocols/P5-study-map.tsv"
SIDECAR = "protocols/P5-repo.sha256"
STUDY_LOCKS = ("protocols/P5.sha256", "protocols/P5-v2.sha256", "protocols/P4.sha256")
J, L, S = "study_support/s1_judge/", "study_support/s2_levels/", "study_support/s3_scoring/"
PORTED = {
    **{J + f"{m}.py": f"eval/{m}.py" for m in ("judge", "transport", "parallel", "grouping")},
    J + "judge.yaml": "eval/judge.yaml",
    J + "gemma.json": "eval/gemma.json",
    J + "gemma_checkpoint.json": "infra/gemma/checkpoint.json",
    **{L + f"{m}.py": f"eval/{m}.py" for m in ("decision", "content", "audience", "meaning")},
    **{S + f"{m}.py": f"eval/{m}.py" for m in ("core", "stats")},
    "step4/s2_skill_comparison/ab_skills.py": "eval/ab_skills.py",
}
WRITING = {  # inputs of a writing-arm score, see study_support/s2_levels/meaning.py
    "step4/s1_skills/audience_adapter.py": "agent/.agents/skills/audience_adapter.py",
    "step3/s2_answer_stages/prompts.py": "agent/harness/prompts.py",
    "step3/s3_agent_loop/loop.py": "agent/harness/loop.py",
}


def lock_hashes(path) -> dict[str, str]:
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)", line)
        core.require(match is not None, "Invalid sha256sum line")
        digest, name = match.groups()
        name = name.removeprefix("./")
        core.require(result.get(name, digest) == digest, "Contradictory lock entry")
        result[name] = digest
    return result


def current() -> dict[str, str]:
    """Digest of every evaluator file that a run of this repository hashes, except the protocol."""
    files = [p for p in core.program_files() if p != core.PROTOCOL]
    files += [core.ROOT / p for p in WRITING]
    return {os.path.relpath(p, core.ROOT): core.sha(p) for p in files}


def study() -> dict[str, str]:
    """The study's code inventory as sealed by its own locks."""
    result = {}
    for name in STUDY_LOCKS:
        for path, digest in lock_hashes(core.ROOT / name).items():
            core.require(result.get(path, digest) == digest, "Study locks disagree")
            result[path] = digest
    return result


def build():
    """Write the map from the working tree and the study locks."""
    now, then = current(), study()
    ported = {**PORTED, **WRITING}
    core.require(set(ported) <= set(now) and set(ported.values()) <= set(then), "Unknown mapped file")
    rows = [(p, now[p], ported.get(p, "-"), then.get(ported.get(p), "-")) for p in sorted(now)]
    rows += [("-", "-", s, then[s]) for s in sorted(set(then) - set(ported.values()))]
    with (core.ROOT / MAP).open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(("path", "sha256", "study_path", "study_sha256"))
        writer.writerows(rows)
    return core.ROOT / MAP


def study_code() -> dict[str, str]:
    """The study inventory, valid only while the sealed map matches the current evaluator."""
    try:
        sealed = lock_hashes(core.ROOT / SIDECAR).get(MAP)
        core.require(sealed is not None and core.sha(core.ROOT / MAP) == sealed, "Unsealed study map")
        with (core.ROOT / MAP).open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        then = study()
    except OSError:
        raise ValueError("Missing study map or study lock") from None
    core.require(
        {r["path"]: r["sha256"] for r in rows if r["path"] != "-"} == current(),
        "Evaluation code differs from the study map",
    )
    mapped = {r["study_path"]: r["study_sha256"] for r in rows if r["study_path"] != "-"}
    core.require(mapped == then, "Study map differs from the study locks")
    return mapped


if __name__ == "__main__":
    print(build().relative_to(core.ROOT))
