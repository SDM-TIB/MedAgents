"""S3/S4 · Bridge from this repository to the study's P3 and P4 code locks.

The study locked its answer system under the archive's paths (agent/…, infra/…). This repository
moved the same code into step3/ and step4/s1_skills/ and changed only paths, imports and the
operational parts listed in protocols/DEVIATIONS.md. protocols/P3-study-map.tsv and
protocols/P4-study-map.tsv record, per file of the study lock, the study path and digest next to
the current path and digest.

Columns: study_path, study_sha256, path, sha256, state.
state: identical (same bytes) · ported (paths and imports changed) · not ported (operational code).
Regenerate after any code change: python -m step3.study_map
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
L, S, H, M, K = ("step3/s3_agent_loop", "step3/s2_answer_stages", "step3/s4_native_harness",
                 "step3/s1_model_selection", "step4/s1_skills")
PORTED = {
    **{f"agent/harness/{m}.py": f"{L}/{m}.py" for m in
       "__init__ config cli corpus images loop retrieval sandbox tracer".split()},
    "agent/harness/prompts.py": f"{S}/prompts.py",
    "agent/harness/budget.yaml": f"{S}/budget.yaml",
    "agent/harness/skills.py": f"{K}/skills.py",
    **{f"agent/harness/adapters/{m}": f"{H}/adapters/{m}" for m in
       "__init__.py base.py codex.py pi.py qwen.py qwen_runner.py codex_sdk_runner.mjs".split()},
    **{f"agent/harness/{m}": f"{H}/{m}" for m in
       ("setup.sh requirements.txt requirements.lock.txt requirements-sandbox.txt "
        "package.json package-lock.json").split()},
    **{f"agent/tools/{m}.py": f"{L}/tools/{m}.py" for m in
       "__init__ bash client mcp_server read_page render search_corpus service".split()},
    **{f"agent/stages/{m}.py": f"{S}/{m}.py" for m in
       "__init__ render s0_closed s1_text_rag s2_mm_rag s3_agent".split()},
    **{f"agent/models/{m}.yaml": f"{M}/{m}.yaml" for m in "qwen4 inkling2 lfm3 astra".split()},
    "agent/screen_dev.py": f"{M}/screen_dev.py",
    "infra/study_design.py": f"{S}/study_design.py",
    "agent/.agents/skills/writing-for-experts/SKILL.md": f"{K}/writing-for-experts/SKILL.md",
    "agent/.agents/skills/writing-for-patients/SKILL.md": f"{K}/writing-for-patients/SKILL.md",
    "agent/.agents/skills/audience_adapter.py": f"{K}/audience_adapter.py",
    **{f"protocols/{m}": f"protocols/{m}" for m in ("P3.md", "P3-selection.md", "P4.md")},
}
# Study lock entries without a counterpart here: provider routing, model serving, run controllers
# and the environment files of the study checkout.
NOT_PORTED = ("agent/models/screen_dev.py", "infra/generation.py", "infra/lfm/", "infra/record.py",
              "infra/study_eval.py", "infra/study_run.py", "infra/study_session.py", "infra/vast.py",
              "infra/vision.py", "pyproject.toml", "uv.lock")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def study_lock(name: str, root: Path = ROOT) -> dict[str, str]:
    entries = {}
    for line in (root / f"protocols/{name}.sha256").read_text(encoding="utf-8").splitlines():
        value, path = line.split(maxsplit=1)
        entries[path.removeprefix("*").removeprefix("./")] = value
    return entries


def rows(name: str, root: Path = ROOT) -> list[tuple[str, str, str, str, str]]:
    result = []
    for study_path, study_sha in sorted(study_lock(name, root).items()):
        if study_path in PORTED:
            path = PORTED[study_path]
            current = digest(root / path)
            result.append((study_path, study_sha, path, current, "identical" if current == study_sha else "ported"))
        elif study_path.startswith(NOT_PORTED):
            result.append((study_path, study_sha, "-", "-", "not ported"))
        else:
            raise ValueError(f"Unmapped study file: {study_path}")
    return result


def build(root: Path = ROOT) -> list[Path]:
    written = []
    for name in ("P3", "P4"):
        target = root / f"protocols/{name}-study-map.tsv"
        with target.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
            writer.writerow(("study_path", "study_sha256", "path", "sha256", "state"))
            writer.writerows(rows(name, root))
        written.append(target)
    return written


def check(root: Path = ROOT) -> None:
    """The stored maps match the working tree, and files that carry study content are unchanged."""
    # Model files, budget, prompts, skills, protocols and pinned packages carry study content.
    fixed = (".yaml", ".md", ".mjs", ".json", ".lock.txt", "-sandbox.txt", "/prompts.py")
    for name in ("P3", "P4"):
        with (root / f"protocols/{name}-study-map.tsv").open(encoding="utf-8", newline="") as stream:
            stored = [tuple(row) for row in csv.reader(stream, delimiter="\t")][1:]
        if stored != rows(name, root):
            raise ValueError(f"{name} study map is stale: python -m step3.study_map")
        for study_path, _, _, _, state in stored:
            if study_path.endswith(fixed) and state == "ported":
                raise ValueError(f"Study record changed: {study_path}")


if __name__ == "__main__":
    for path in build():
        print(path.relative_to(ROOT))
    check()
