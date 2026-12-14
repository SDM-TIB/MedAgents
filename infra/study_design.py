"""Register the study matrix without opening the test questions.

The private design fixes every arm, source link and comparison before generation.
Only response hashes can be added when converting it into the P5 scoring plan.
All paths recorded here are relative to the project root.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from agent import screen_dev
from agent.harness import config
from eval import core
from eval.core import ROOT, SEED, read, require, sha, write
from retrieval.records import DB, LOCK, lock_hashes

JUDGE = "gemma-openrouter"
FALLBACK = "gemma-vllm"
CALL_LIMIT = 3000
PREFERENCE_LIMIT = 250
PHASES = ("screen", "dev", "test")
STAGES = {"s0": "s0_closed", "s1": "s1_text_rag", "s2": "s2_mm_rag", "s3": "s3_agent", "render": "render"}


def matrix(phase, selected=None):
    """Build the same controlled experiment for the selected pair of generators."""
    require(phase in PHASES, "Unknown phase")
    arms, pairs = {}, {}

    def add(key, model, stage, *, images=True, skills="off", source=None):
        arms[key] = {"model": model, "stage": stage, "images": images, "skills": skills, "source": source}

    def pair(key, baseline, candidate, skills=False):
        pairs[key] = {"baseline": baseline, "candidate": candidate, "skills": skills}

    if phase == "screen":
        for candidate in screen_dev.CANDIDATES:
            add(candidate, candidate, "s3")
        return arms, pairs

    require(selected in screen_dev.CANDIDATES, "Select an open candidate first")
    for role, name in (("open", selected), ("astra", "astra")):
        for i in range(4):
            add(f"{role}_s{i}", name, f"s{i}")
        add(f"{role}_no_image", name, "s3", images=False)
        for label, skill in (("without", "off"), ("with", "auto")):
            add(f"{role}_{label}", name, "render", skills=skill, source=f"{role}_s3")
        for i in range(1, 4):
            pair(f"{role}_step{i}", f"{role}_s{i - 1}", f"{role}_s{i}")
        pair(f"{role}_images", f"{role}_no_image", f"{role}_s3")
        pair(f"{role}_skills", f"{role}_without", f"{role}_with", True)
    pair("frontier_s3", "open_s3", "astra_s3")
    return arms, pairs


def location(phase):
    require(phase in PHASES, "Unknown phase")
    return ROOT / "build/study" / sha(ROOT / LOCK) / phase


def _selection(locks):
    selected = config.load_yaml(screen_dev.SELECTED)
    screen = ROOT / selected["screen"]
    require(sha(screen) == selected["screen_sha256"], "Screen changed")
    data = read(screen)
    require(data["locks"] == locks and data["commit"] == selected["git"], "Wrong screening lock")
    require(
        data == read(ROOT / "build/eval-seals/dev-screen" / (locks["benchmark"] + ".json")),
        "Missing or altered screening reservation",
    )
    name = selected["selected"]
    require(name in screen_dev.CANDIDATES and name == selected["ranking"][0], "Invalid selection")
    require(config.load_model(name)["_sha256"] == selected["model_file_sha256"], "Changed selected model")
    return name, data["runs"][name]


def development_receipt():
    """Require the completed development matrix before test registration."""
    folder = location("dev")
    closure = read(folder / "complete.json")
    require(
        closure["phase"] == "dev"
        and closure["design_sha256"] == sha(folder / "design.json")
        and read(folder / "design.json") == design("dev"),
        "Development conditions changed",
    )
    plan = read(folder / "design.json")
    expected = {
        *("score-" + key for key in plan["arms"] if "reuse_sha256" not in plan["arms"][key]),
        *("compare-" + key for key in plan["comparisons"]),
    }
    require(set(closure["receipts"]) == expected, "Incomplete development evidence")
    for key, digest in closure["receipts"].items():
        require(sha(folder / f"{key}.json") == digest, "Changed development receipt")
    return sha(folder / "complete.json")


def design(phase):
    """Only development checks and recorded digests are needed at registration."""
    # P5 records the whole working tree. Check that same scope before a
    # reservation or model call, even when only documentation has changed.
    require(not core.git("status", "--porcelain"), "Study requires a clean working tree")
    locks = screen_dev._locks()
    commit = screen_dev._head()
    frozen = read(ROOT / "retrieval/FROZEN.yaml")
    require(sha(ROOT / DB) == frozen["inputs_sha256"]["files"][DB], "Corpus changed")
    name, previous = None, None
    if phase != "screen":
        name, previous = _selection(locks)
        locks["selected"] = sha(screen_dev.SELECTED)
    arms, comparisons = matrix(phase, name)
    split = "test" if phase == "test" else "dev"
    questions = f"benchmark/{split}.jsonl"
    question_digest = lock_hashes(ROOT / LOCK)[questions]
    for key, arm in arms.items():
        name = arm["model"]
        arm["model_sha256"] = config.load_model(name)["_sha256"]
        arm["run_id"] = f"cc-{locks['benchmark'][:12]}-{phase}-{key}"
        if phase == "dev" and key == "open_s3":
            # Never rerun the model selected on the same development questions.
            source = Path(previous["responses"]).resolve()
            require(
                source.parent.parent == ROOT / "runs" and sha(source) == previous["responses_sha256"],
                "Changed development research source",
            )
            arm["run_id"] = source.parent.name
            arm["reuse_sha256"] = previous["responses_sha256"]
    return {
        "version": 1,
        "phase": phase,
        "development_sha256": development_receipt() if phase == "test" else None,
        "split": split,
        "commit": commit,
        "seed": SEED,
        "locks": locks,
        "questions": questions,
        "question_sha256": question_digest,
        "corpus_sha256": sha(ROOT / DB),
        "arms": arms,
        "comparisons": comparisons,
        "judge_provider": JUDGE,
        "judge_fallback": FALLBACK,
        "max_calls": CALL_LIMIT,
        "preference_max_calls": PREFERENCE_LIMIT,
    }


def register(phase):
    plan = design(phase)
    area = location(phase)
    area.mkdir(mode=0o700, parents=True, exist_ok=True)
    write(area / "design.json", plan)
    return area / "design.json"


def verified(phase):
    plan = read(location(phase) / "design.json")
    require(plan == design(phase), "The pinned design has changed")
    return plan


def responses(arm):
    return ROOT / "runs" / arm["run_id"] / "responses.jsonl"


def check_generation(plan, key):
    """Reject changed configuration, incomplete attempts, and cross-arm file swaps."""
    arm = plan["arms"][key]
    path = responses(arm)
    manifest = read(path.parent / "manifest.json")
    expected = {
        "run_id": arm["run_id"],
        "stage": arm["stage"],
        "state": "completed",
        "images": arm["images"],
        "skills_mode": arm["skills"],
        "seed": plan["seed"],
    }
    require(all(manifest[k] == v for k, v in expected.items()), "Generation differs from registration")
    require(
        manifest["model"]["name"] == arm["model"]
        and manifest["model_file"]["sha256"] == arm["model_sha256"],
        "Wrong generator",
    )
    require(manifest["benchmark"]["sha256"] == plan["question_sha256"], "Questions changed")
    require(manifest["budget_sha256"] == config.canonical_sha256(config.load_budget()), "Changed budget")
    if arm["stage"] != "s0":
        require(manifest["corpus"]["sha256"] == plan["corpus_sha256"], "Wrong corpus")
    if arm["stage"] in ("s1", "s2", "s3"):
        require(manifest["retrieval"]["frozen_sha256"] == plan["locks"]["retrieval"], "Search changed")
    if arm["source"]:
        parent = responses(plan["arms"][arm["source"]])
        require(
            Path(manifest["source_responses"]["path"]).resolve() == parent
            and manifest["source_responses"]["sha256"] == sha(parent),
            "Wrong research input",
        )
    require(not path.is_symlink() and path.resolve() == path, "Indirect response path")
    require(
        manifest["benchmark"]["questions"] > 0
        and (ROOT / manifest["benchmark"]["path"]).resolve() == ROOT / plan["questions"]
        and not any(x.get("error_type") in {"configuration", "invalid_input"} for x in manifest["aborted"]),
        "Invalid question configuration",
    )
    rows = core.rows(path)
    questions = [r["question_id"] for r in core.rows(ROOT / plan["questions"])]
    require(
        len(rows) == manifest["benchmark"]["questions"] == len(questions)
        and screen_dev._ids(rows) == sorted(questions)
        and all(
            r["model"] == arm["model"]
            and r["stage"] == arm["stage"]
            and r.get("error_type") not in {"configuration", "invalid_input"}
            for r in rows
        ),
        "Incomplete or inconsistent generation",
    )
    digest = sha(path)
    require(digest == manifest["outputs_sha256"]["responses.jsonl"], "Response file changed")
    if "reuse_sha256" in arm:
        require(digest == arm["reuse_sha256"], "Screen output changed")
    else:
        require(
            manifest["git"] == {"commit": plan["commit"], "dirty_agent_or_protocols": False},
            "Wrong generation commit",
        )
        reservation = read(location(plan["phase"]) / f"generate-{key}.json")
        require(
            reservation["design_sha256"] == sha(location(plan["phase"]) / "design.json")
            and reservation["run_id"] == arm["run_id"],
            "Wrong generation reservation",
        )
    return digest


def reserve(plan, key):
    """Called after service startup and before the first question read for this arm."""
    arm = plan["arms"][key]
    require("reuse_sha256" not in arm, "Use the original development screen")
    if arm["source"]:
        check_generation(plan, arm["source"])
    require(not responses(arm).parent.exists(), "Generation directory already exists")
    area = location(plan["phase"])
    require(read(area / "design.json") == plan, "Registration changed")
    write(
        area / f"generate-{key}.json",
        {"run_id": arm["run_id"], "started": core.now(), "design_sha256": sha(area / "design.json")},
    )
    return area / f"generate-{key}.json"


def admit(stage, args):
    """Check all settings before reserving an arm and accessing any test question."""
    plan = verified(args.study_phase)
    key = args.arm
    require(key in plan["arms"], "Unknown study arm")
    arm = plan["arms"][key]
    require(
        args.model == arm["model"]
        and stage == arm["stage"]
        and (args.images == "on") == arm["images"]
        and getattr(args, "skills", "off") == arm["skills"]
        and args.seed == plan["seed"]
        and args.jobs > 0
        and not args.question_id
        and args.limit is None
        and args.final_test == (plan["split"] == "test")
        and args.run_id == arm["run_id"]
        and Path(args.runs_dir).resolve() == ROOT / "runs"
        and Path(args.budget).resolve() == config.BUDGET_FILE
        and Path(args.benchmark).resolve() == ROOT / plan["questions"]
        and Path(getattr(args, "skills_dir", config.SKILLS_DIR)).resolve() == config.SKILLS_DIR,
        "Invocation differs from the pinned design",
    )
    if stage != "s0":
        require(Path(args.corpus).resolve() == ROOT / DB and not args.image_path_template, "Wrong corpus")
    if stage in ("s1", "s2", "s3"):
        import shlex

        from infra.retrieval_gpu.client import COMMAND, CONNECTION

        words = shlex.split(args.retrieval_cmd)
        require(
            args.retrieval_cmd == os.environ.get(COMMAND)
            and args.retrieval_mode == "oneshot"
            and Path(args.retrieval_cwd).resolve() == ROOT
            and len(words) == 8
            and Path(words[0]).name.startswith("python")
            and words[1:5] == ["-m", "infra.retrieval_gpu", "search", "--connection"]
            and words[5] == os.environ.get(CONNECTION)
            and Path(words[5]).is_file()
            and words[6:] == ["--query={query}", "--k={k}"],
            "Use the private P2 service",
        )
        screen_dev._search_method({"command": args.retrieval_cmd, "mode": args.retrieval_mode})
    if arm["source"]:
        require(
            Path(args.source).resolve() == responses(plan["arms"][arm["source"]]) and args.language == "en",
            "Wrong writing input",
        )
    if arm["model"] in ("qwen4", "inkling2"):
        require(
            os.getenv("CARDIOCITE_PROVIDER_PORT") and os.getenv("CARDIOCITE_PROVIDER_TOKEN"),
            "No pinned provider relay",
        )
    if arm["model"] == "lfm3":
        require(
            os.getenv("CARDIOCITE_LFM3_BASE_URL", "").startswith("http://127.0.0.1:"),
            "No verified LFM endpoint",
        )
    reserve(plan, key)
    # The plan is registered from the lock file alone. Read test bytes only after reservation.
    require(sha(ROOT / plan["questions"]) == plan["question_sha256"], "Question digest changed")


def scoring_plan():
    """Seal the one-time P5 plan only after all fourteen generations have completed."""
    plan = verified("test")
    answers = {key: check_generation(plan, key) for key in plan["arms"]}
    require(len(set(answers.values())) == len(answers), "Duplicate response artifacts")
    area = location("test")
    path = area / "evaluation.json"
    write(
        path,
        {
            "lock_sha256": plan["locks"]["benchmark"],
            "protocol_sha256": sha(core.PROTOCOL),
            "judge_provider": plan["judge_provider"],
            "judge_fallback": plan["judge_fallback"],
            "arms": answers,
            "comparisons": plan["comparisons"],
            "design_sha256": sha(area / "design.json"),
        },
    )
    core.validate_test_plan(path, provider=JUDGE)
    return path


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=(*PHASES, "seal-test"))
    phase = parser.parse_args().phase
    print((scoring_plan() if phase == "seal-test" else register(phase)).relative_to(ROOT))
