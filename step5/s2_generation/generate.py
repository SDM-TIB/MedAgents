"""Generate one response per question. Access to references ends at public_question."""

import argparse
import copy
import hashlib
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

from step3.s2_answer_stages import prompts
from step3.s3_agent_loop import config, images, loop, tracer
from step3.s3_agent_loop.retrieval import Hit
from step3.s5_runtime.runtime import initial_prompt
from step5.s1_inputs.roster import SEAL, check, roster, sha

HERE = Path(__file__).resolve().parent
SETTINGS = json.loads((HERE / "models.json").read_text())
SKILLS = HERE.parents[1] / "step4/s1_skill_generation/.agents/skills"
INSTRUCTION = (HERE / "instruction.md").read_text().strip()


class SharedIndex:
    """Only the immutable search index survives the end of a question."""

    def __init__(self, index):
        self.index = index

    def search(self, query, k):
        return [Hit(r["page_id"], r["score"]) for r in self.index(query, k)]

    def close(self):
        # The outer context manager owns the shared GPU allocation.
        pass


class TestRun(loop.QuestionRun):
    def __init__(self, spec, q, index):
        super().__init__(spec, q)
        self.index = index

    def _open_search(self):
        return SharedIndex(self.index)

    def _adapter(self, harness):
        if harness == "chat":
            from .chat import ChatAdapter

            return ChatAdapter()
        return loop.get_adapter(harness)

    def _compose(self, budget):
        pages = self._retrieve_once()
        check(len(pages) == 10 and len(self.staged) == 2, "Incomplete evidence or skill catalogue")
        attached = [
            images.prepare(
                p.image_path,
                self.delivery_dir,
                budget["images"]["max_side_px"],
                source_sha256=p.image_sha256,
                page_id=p.page_id,
                fmt=budget["images"]["format"],
            )
            for p in pages[: budget["rag"]["image_pages"]]
        ]
        # Remove the benchmark audience hint before the prompt reaches the model.
        text = initial_prompt(self.q["question"], self.audience, budget, pages, attached)
        hint = prompts.reader_line(self.audience)
        check(text.count(hint) == 1, "Unexpected audience hint")
        return text.replace(hint, INSTRUCTION), attached


def configure(name, transport):
    model = copy.deepcopy(SETTINGS["models"][name])
    if transport == "chat":
        url = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
        parsed = urlsplit(url)
        check(
            parsed.hostname and not (parsed.username or parsed.password or parsed.query or parsed.fragment),
            "Use a base URL without credentials",
        )
        key = "LLM_API_KEY" if os.environ.get("LLM_API_KEY") else "OPENAI_API_KEY"
        check(os.environ.get(key), "Missing API key")
        model.update(
            harness="chat",
            model_id=os.environ.get("LLM_MODEL", model["model_id"]),
            endpoint={"base_url": url, "api_key_env": key},
        )
        for field in ("auth", "codex_binary", "qwen_agent", "revision"):
            model.pop(field, None)
    elif name == "astra":
        model["codex_binary"] = shutil.which("codex") or model["codex_binary"]
        check(Path(model["codex_binary"]).is_file(), "Codex missing")
    else:
        check(config.secret("OPENROUTER_API_KEY"), "Missing native model key")
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=SETTINGS["models"])
    parser.add_argument("--transport", choices=["native", "chat"], default="chat")
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=config.DEFAULT_CORPUS)
    args = parser.parse_args()
    os.umask(0o077)
    questions = [loop.public_question(q) for q in roster()]
    model = configure(args.arm, args.transport)
    check(
        (config.SANDBOX_PYTHON_ENV / "bin/python").exists() and shutil.which("bwrap"),
        "Missing Step 3 sandbox",
    )
    check(args.corpus.is_file(), "Build the Step 1 corpus first")
    from step2.s4_combined_search.frozen_search import FrozenSearch

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    spec = loop.RunSpec(
        out.name,
        out,
        "s3",
        model,
        SETTINGS["budget"],
        skills_mode="auto",
        skills_dir=SKILLS,
        seed=SETTINGS["seed"],
        corpus_path=args.corpus.resolve(),
    )
    with args.corpus.open("rb") as db:
        corpus_digest = hashlib.file_digest(db, "sha256").hexdigest()
    metadata = {
        "model": model,
        "seed": spec.seed,
        "budget": spec.budget,
        "jobs": SETTINGS["jobs"],
        "git": config.git_commit(),
        "hardware": loop.hardware(),
        "code": {p.name: config.file_sha256(p) for p in HERE.glob("*.py")},
        "started": time.time(),
        "roster_sha256": SEAL["filtered_sha256"],
        "corpus_sha256": corpus_digest,
        "skills": {p.parent.name: sha(p.read_bytes()) for p in SKILLS.glob("*/SKILL.md")},
        "instruction_sha256": sha(INSTRUCTION.encode()),
        "cost_usd": None,
    }
    (out / "start.json").write_text(json.dumps(metadata, indent=2))
    completed = 0
    try:
        with FrozenSearch() as index, (out / "responses.jsonl").open("x") as stream:

            def one(q):
                return tracer.scrub(TestRun(spec, q, index).execute())

            with ThreadPoolExecutor(SETTINGS["jobs"]) as pool:
                for q, r in zip(questions, pool.map(one, questions), strict=True):
                    check(r["question_id"] == q["question_id"], "Unexpected answer ID")
                    print(json.dumps(r), file=stream, flush=True)
                    completed += 1
    finally:
        metadata.update(
            seconds=time.time() - metadata["started"],
            completed=completed,
            aborted=completed != len(questions),
            outputs={str(p.relative_to(out)): config.file_sha256(p) for p in out.rglob("*.jsonl")},
        )
        (out / "manifest.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
