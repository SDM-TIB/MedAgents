"""Shared fixtures. All data is synthetic; no benchmark, corpus or credential is read."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

from step3.s3_agent_loop import config, loop
from step3.s3_agent_loop.corpus import Corpus
from step3.s3_agent_loop.retrieval import RetrievalClient
from step3.s3_agent_loop.sandbox import Sandbox
from step3.s3_agent_loop.tools.service import ToolContext, ToolService
from step3.s3_agent_loop.tracer import Tracer
from step3.s4_native_harness.adapters.base import Adapter, AdapterResult, Launch
from step3.tests import synthetic

FAKE_HARNESS = Path(__file__).with_name("fake_harness.py")
CANARY = "MUST-NOT-LEAK"


def pytest_configure(config):
    config.addinivalue_line("markers", "live: calls a real model endpoint (needs CARDIOCITE_LIVE=1)")


def pytest_collection_modifyitems(items):
    """Loop, tool and sandbox tests run real sandboxed commands and need the harness environment."""
    if (config.SANDBOX_PYTHON_ENV / "bin" / "python").exists():
        return
    skip = pytest.mark.skip(reason="harness environment missing: run step3/s4_native_harness/setup.sh")
    for item in items:
        if item.path.parent == Path(__file__).parent and item.path.name in (
            "test_loop.py", "test_tools.py", "test_sandbox.py"
        ):
            item.add_marker(skip)


@pytest.fixture(scope="session")
def root():
    """Scratch space inside build/harness-env, so that nothing is written elsewhere."""
    base = config.ENV_DIR / "tmp"
    base.mkdir(parents=True, exist_ok=True)
    path = Path(tempfile.mkdtemp(prefix="pytest-", dir=base))
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture(scope="session")
def fixture(root):
    return synthetic.build(root / "fixture")


@pytest.fixture
def tmp(root):
    return Path(tempfile.mkdtemp(prefix="t-", dir=root))


@pytest.fixture
def budget():
    budget = config.load_budget()
    budget.update(wall_clock_s=60, kill_grace_s=2)
    budget["search"]["timeout_s"] = 30
    return budget


class Toolbox:
    def __init__(self, tmp, fixture, budget, images=True, tools=("search_corpus", "read_page", "bash"), watcher=None):
        self.workspace = tmp / "workspace"
        self.workspace.mkdir(exist_ok=True)
        self.corpus = Corpus(fixture["db"], repo_root=config.REPO_ROOT)
        self.retrieval = RetrievalClient(fixture["retrieval_cmd"], timeout_s=30)
        self.tracer = Tracer(tmp / "trace.jsonl", "unit", "q")
        self.ctx = ToolContext(corpus=self.corpus, retrieval=self.retrieval,
                               sandbox=Sandbox(self.workspace, config.SANDBOX_PYTHON_ENV), budget=budget,
                               images_enabled=images, workspace=self.workspace, delivery_dir=tmp / "delivered",
                               tracer=self.tracer, enabled_tools=tools, skill_watcher=watcher)
        self.service = ToolService(self.ctx)

    def events(self):
        self.tracer._handle.flush()
        return [json.loads(line) for line in self.tracer.path.read_text().splitlines()]


@pytest.fixture
def toolbox(tmp, fixture, budget):
    made = []

    def make(**kwargs):
        made.append(Toolbox(tmp, fixture, kwargs.pop("budget", budget), **kwargs))
        return made[-1]
    yield make
    for box in made:
        box.tracer.close()
        box.corpus.close()


class ScriptedAdapter(Adapter):
    name = "scripted"

    def __init__(self):
        self._result = AdapterResult()

    def launch(self, job):
        argv = [sys.executable, str(FAKE_HARNESS), "--mode", job.model["scripted_mode"]]
        if job.socket_path:
            argv += ["--socket", str(job.socket_path)]
        for path in job.model.get("probe", []):
            argv += ["--probe", str(path)]
        env = config.base_env()
        env.update(job.model.get("scripted_env", {}))
        return Launch(argv, env, str(job.workspace), stdin=job.prompt)

    def handle_line(self, line, emit):
        event = json.loads(line)
        if event["event"] == "final":
            self._result.final_text = event["text"]
            emit("model_message", text=event["text"], final=True)
        elif event["event"] == "message":
            emit("model_message", text=event["text"])
        elif event["event"] == "usage":
            self._result.usage = event["usage"]
            emit("usage", usage=event["usage"])
        elif event["event"] == "tool":
            emit("native_tool_call", name="cardiocite.read_page", foreign=False, **{k: v for k, v in event.items()
                                                                                    if k != "event"})

    def result(self):
        return self._result

    def versions(self):
        return {"scripted": "1"}


@pytest.fixture
def scripted(monkeypatch, tmp, fixture, budget):
    """Run the real loop with the scripted harness. Returns ``run(stage, mode, **options)``."""
    monkeypatch.setattr(loop, "get_adapter", lambda harness: ScriptedAdapter())
    counter = [0]

    def run(stage, mode, *, questions=None, images=True, skills="off", sources=None, env=None, probe=(),
            budget_override=None, vision=True):
        counter[0] += 1
        model = {"name": "scripted", "model_family": "test", "model_id": "scripted-1", "harness": "codex_cli",
                 "scripted_mode": mode, "scripted_env": env or {}, "probe": [str(p) for p in probe], "vision": vision}
        spec = loop.RunSpec(run_id=f"run{counter[0]}", run_dir=tmp / f"run{counter[0]}", stage=stage, model=model,
                            budget=budget_override or budget, images=images, skills_mode=skills,
                            corpus_path=fixture["db"], retrieval_cmd=fixture["retrieval_cmd"], seed=0)
        outcome = loop.run(spec, questions or fixture["questions"], benchmark_path=fixture["benchmark"],
                           sources=sources)
        outcome["run_dir"] = spec.run_dir
        return outcome
    return run


def all_text(directory: Path) -> str:
    """Concatenated content of every file below ``directory`` (binary files decoded leniently)."""
    return "\n".join(p.read_bytes().decode("utf-8", "replace") for p in sorted(directory.rglob("*")) if p.is_file())
