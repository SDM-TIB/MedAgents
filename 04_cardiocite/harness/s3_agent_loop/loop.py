"""The harness loop: one question, one native harness, one unified trace.

For each question the loop

1. builds an empty private workspace and state directory,
2. starts the tool service (search budget, sandbox, trace) when the stage uses tools,
3. composes the stage prompt from the public question fields only,
4. starts the model in its native harness and relays its events into the trace,
5. enforces the wall-clock safety limit (the only cut-off; there is no step limit),
6. parses the final message into the evaluation contract and writes the response.

The loop itself never calls a model and never decides what the agent does
next; that is the native harness's job.
"""
from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from step3.s2_answer_stages import prompts
from step3.s3_agent_loop import config
from step3.s3_agent_loop import images as imaging
from step3.s3_agent_loop.corpus import Corpus
from step3.s3_agent_loop.retrieval import RetrievalClient
from step3.s3_agent_loop.sandbox import Sandbox
from step3.s3_agent_loop.tools import TOOL_NAMES
from step3.s3_agent_loop.tools.service import ToolContext, ToolServer, ToolService
from step3.s3_agent_loop.tracer import Tracer, scrub, sha256_file, sha256_text, utc_now
from step3.s4_native_harness.adapters import AdapterResult, Job, get_adapter
from step4.s1_skills import skills as skills_mod

STAGE_TOOLS = {"s0": (), "s1": (), "s2": (), "s3": TOOL_NAMES, "render": ("bash",)}
SKILL_MODES = {"off": ("without", "none"), "auto": ("with", "model"), "oracle": ("with", "oracle")}
PUBLIC_FIELDS = ("question_id", "question", "audience", "language")
AUDIENCE_ADAPTER = config.SKILLS_DIR / "audience_adapter.py"


@dataclass
class RunSpec:
    run_id: str
    run_dir: Path
    stage: str
    model: dict
    budget: dict
    images: bool = True
    skills_mode: str = "off"
    corpus_path: Path | None = None
    image_path_template: str | None = None
    retrieval_cmd: str | None = None
    retrieval_mode: str = "oneshot"
    retrieval_cwd: str | None = None
    skills_dir: Path = config.SKILLS_DIR
    seed: int | None = None
    default_language: str | None = None
    extra: dict = field(default_factory=dict)


def public_question(record: dict) -> dict:
    """Reduce a benchmark record to the fields a system may see.

    Reference answers, evidence annotations, split labels and any other field
    of the record are dropped here and never reach a prompt, a workspace, a
    tool or a trace.
    """
    missing = [k for k in ("question_id", "question", "audience") if not str(record.get(k, "")).strip()]
    if missing:
        raise ValueError(f"benchmark record lacks {missing}")
    public = {k: str(record[k]) for k in PUBLIC_FIELDS if record.get(k) not in (None, "")}
    if "language" not in public and record.get("lang"):
        public["language"] = str(record["lang"])
    return public


def load_audience_adapter():
    """Import the P4 packet and parse contract maintained with the skills."""
    if not AUDIENCE_ADAPTER.is_file():
        raise FileNotFoundError(f"paired rendering needs {AUDIENCE_ADAPTER}")
    spec = importlib.util.spec_from_file_location("cardiocite_audience_adapter", AUDIENCE_ADAPTER)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _runtime_dir() -> Path:
    """Short private directory for the tool socket (AF_UNIX paths are limited to 108 bytes)."""
    base = os.environ.get("XDG_RUNTIME_DIR")
    if not base or not os.access(base, os.W_OK):
        base = tempfile.gettempdir()
    return Path(tempfile.mkdtemp(prefix="cardiocite-", dir=base))


def _page_block(page) -> dict:
    return {"page_id": page.page_id, "header": page.header(), "text": page.content_md.strip() or "[no text on this page]"}


def render_blocker(source: dict) -> str | None:
    """Classify a sealed S3 result without changing how P5 scores that result."""
    if source.get("status") == "error":
        return source.get("error_type")
    if source.get("foreign_tool_calls"):
        return "foreign_tool_calls"
    if any(not c["pages"] for c in source["claims"]):
        return "missing_citation"
    if source.get("pages_unknown"):
        return "unknown_page"
    if source.get("pages_unseen"):
        return "unseen_citation"
    return None


class QuestionRun:
    """State of one question; :meth:`execute` returns the response record."""

    def __init__(self, spec: RunSpec, question: dict, source: dict | None = None):
        self.spec = spec
        self.q = public_question(question)
        self.qid = self.q["question_id"]
        self.source = source
        safe = config.safe_id(self.qid)
        self.work = spec.run_dir / "work" / safe
        self.workspace = self.work / "workspace"
        self.state_dir = self.work / "state"
        self.delivery_dir = self.work / "delivered"
        self.tracer = Tracer(spec.run_dir / "traces" / f"{safe}.jsonl", spec.run_id, self.qid)
        self.audience: str | None = self.q.get("audience")
        self.staged: list = []
        self.oracle_skill: str | None = None
        self.corpus: Corpus | None = None
        self.retrieval: RetrievalClient | None = None
        self.service: ToolService | None = None
        self.server: ToolServer | None = None
        self.watcher = None
        self.socket_dir: Path | None = None
        self.provided_pages: list[str] = []
        self.packet = None
        self.packet_meta: dict = {}
        self.retrieval_s = 0.0
        self.foreign_calls = 0
        self.model_reported = None
        self.prompt_images = 0

    # -- helpers -------------------------------------------------------------
    def _emit_adapter(self, type: str, **fields) -> None:
        if type == "native_tool_call" and fields.get("foreign"):
            self.foreign_calls += 1
        self.tracer.emit("adapter", type, **fields)

    def _skill_meta(self) -> dict:
        arm, selection = SKILL_MODES[self.spec.skills_mode]
        if self.spec.stage not in ("s3", "render"):
            arm, selection = "without", "none"
        loaded = self.service.summary()["skills_loaded"] if self.service else []
        return {"skill_arm": arm, "skill_selection": selection, "skill": loaded[0] if len(loaded) == 1 else None,
                "skills_loaded": loaded,
                "skill_expected": skills_mod.expected_skill(self.audience) if self.audience else None}

    def _base_record(self) -> dict:
        model = self.spec.model
        return {
            "question_id": self.qid, "model": model["name"], "model_family": model["model_family"],
            "model_id": model["model_id"], "harness": model["harness"], "run_id": self.spec.run_id,
            "stage": self.spec.stage, "images": self.spec.images, "audience": self.audience,
            "status": "error", "claims": [], "error_type": None, "error": None, "elapsed_seconds": None,
        }

    # -- setup ---------------------------------------------------------------
    # Step 5 shares a read-only index across isolated questions.
    # Other stages keep their original subprocess and native adapters.
    def _adapter(self, harness):
        return get_adapter(harness)

    def _open_search(self):
        spec = self.spec
        if not spec.retrieval_cmd:
            raise config.ConfigError("no retrieval command configured")
        return RetrievalClient(spec.retrieval_cmd, spec.retrieval_mode, spec.budget["search"]["timeout_s"],
                                         cwd=spec.retrieval_cwd or str(config.REPO_ROOT))

    def _setup(self) -> tuple[str, list, tuple[str, ...]]:
        spec, stage = self.spec, self.spec.stage
        for directory in (self.workspace, self.state_dir, self.delivery_dir):
            directory.mkdir(parents=True, exist_ok=False)
        self.audience = skills_mod.normalise_audience(self.q["audience"])
        tools = STAGE_TOOLS[stage]

        if stage != "s0":
            self.corpus = Corpus(spec.corpus_path, spec.image_path_template, repo_root=config.REPO_ROOT)
        if stage in ("s1", "s2", "s3"):
            self.retrieval = self._open_search()

        if stage in ("s3", "render") and spec.skills_mode != "off":
            available = skills_mod.discover(spec.skills_dir)
            if spec.skills_mode == "oracle":
                self.oracle_skill = skills_mod.expected_skill(self.audience)
                chosen = skills_mod.select_for_mode(self.oracle_skill, available)
            else:
                chosen = skills_mod.select_for_mode("auto", available)
            self.staged = skills_mod.stage(chosen, self.workspace)
            if stage != "render":
                self.watcher = skills_mod.SkillAccessWatcher(self.staged)
        if stage == "render" and not self.staged:
            tools = ()

        # Stages 1 and 2 issue exactly one search; stage 3 has the shared budget.
        budget = json.loads(json.dumps(spec.budget))
        if stage in ("s1", "s2"):
            budget["search"]["calls"] = 1
        images_enabled = spec.images and bool(spec.model.get("vision", True))
        sandbox = Sandbox(self.workspace, config.SANDBOX_PYTHON_ENV,
                          budget["bash"]["max_file_bytes"]) if "bash" in tools and stage != "render" else None
        ctx = ToolContext(corpus=self.corpus, retrieval=self.retrieval, sandbox=sandbox, budget=budget,
                          images_enabled=images_enabled, workspace=self.workspace, delivery_dir=self.delivery_dir,
                          tracer=self.tracer, enabled_tools=tools if stage in ("s3", "render") else ("search_corpus",),
                          skill_watcher=self.watcher, render_skills=self.staged if stage == "render" else None)
        self.service = ToolService(ctx)
        self.images_enabled = images_enabled

        prompt, attached = self._compose(budget)
        self.prompt_images = len(attached)
        return prompt, attached, tools

    def _retrieve_once(self) -> list:
        started = time.monotonic()
        result = self.service.call("search_corpus", {"query": self.q["question"]}, client="stage")
        self.retrieval_s = time.monotonic() - started
        if result.status != "ok":
            raise RuntimeError(f"stage retrieval failed: {result.text[:500]}")
        pages = [self.corpus.get_page(pid) for pid in result.meta["page_ids"]]
        self.provided_pages = [p.page_id for p in pages]
        return pages

    def _compose(self, budget: dict) -> tuple[str, list]:
        spec, stage, q = self.spec, self.spec.stage, self.q  # noqa: F841
        attached: list = []
        if stage == "s0":
            return prompts.s0(q["question"], self.audience), attached
        if stage in ("s1", "s2"):
            pages = self._retrieve_once()[: budget["rag"]["text_pages"]]
            self.provided_pages = [p.page_id for p in pages]
            blocks = [_page_block(p) for p in pages]
            if stage == "s1" or not self.images_enabled:
                return prompts.s1(q["question"], self.audience, blocks), attached
            for page in pages[: budget["rag"]["image_pages"]]:
                if page.image_path is None:
                    raise RuntimeError(f"page image missing for {page.page_id}")
                attached.append(imaging.prepare(page.image_path, self.delivery_dir, budget["images"]["max_side_px"],
                                                source_sha256=page.image_sha256, page_id=page.page_id,
                                                fmt=budget["images"]["format"]))
            return prompts.s2(q["question"], self.audience, blocks, [a.page_id for a in attached]), attached
        if stage == "s3":
            return prompts.s3(q["question"], self.audience, budget, self.images_enabled, self.staged,
                              self.oracle_skill), attached
        return self._compose_render(budget)

    def _compose_render(self, budget: dict) -> tuple[str, list]:
        """Paired re-rendering: the frozen packet is identical in every arm."""
        source = self.source or {}
        if source.get("status") not in ("answered", "insufficient", "error"):
            raise SourceNotCompleted(f"source status is {source.get('status')!r}")
        if (source.get("stage") != "s3" or source.get("skill_arm") != "without"
                or source.get("question_id") != self.qid or source.get("model") != self.spec.model["name"]
                or source.get("model_id") != self.spec.model["model_id"]
                or source.get("audience") != self.audience or source.get("harness") != self.spec.model["harness"]
                or source.get("images") is not True):
            raise SourceNotCompleted("unverified research input")
        if source["status"] != "error":
            if source.get("parse_status") not in {"ok", "ok_fence_stripped"}:
                raise ValueError("unverified S3 parse")
            ids = dict.fromkeys(p for c in source["claims"] for p in c["pages"])
            if source.get("pages_unknown") != [p for p in ids if not self.corpus.has_page(p)]:
                raise ValueError("S3 page catalogue mismatch")
        blocker = render_blocker(source)
        if blocker:
            raise SourceNotCompleted("S3 supplied no renderable evidence", reason=blocker)
        if source["status"] == "error":
            raise ValueError("missing S3 failure reason")
        language = self.q.get("language") or self.spec.default_language
        if not language:
            raise config.ConfigError("paired rendering needs the question language "
                                     "(benchmark field 'language' or --language)")
        adapter_mod = load_audience_adapter()
        claims = [{"text": c["text"], "pages": list(c["pages"])} for c in source.get("claims", [])]
        evidence, blobs, attached = [], [], []
        seen: list[str] = []
        for claim in claims:
            for page_id in claim["pages"]:
                if page_id not in seen:
                    seen.append(page_id)
        for page_id in seen:
            page = self.corpus.get_page(page_id)
            if page is None or page.image_path is None:
                raise ValueError(f"cited page {page_id!r} or its image is not in the corpus")
            item = imaging.prepare(page.image_path, self.delivery_dir, budget["images"]["max_side_px"],
                                   source_sha256=page.image_sha256, page_id=page.page_id,
                                   fmt=budget["images"]["format"])
            attached.append(item)
            blobs.append(Path(item.path).read_bytes())
            evidence.append({"page_id": page.page_id, "image_sha256": page.image_sha256,
                             "delivered_sha256": item.sha256, "text": page.content_md})
        self.provided_pages = seen
        self.packet = adapter_mod.freeze(question_id=self.qid, question=self.q["question"], audience=self.audience,
                                         language=language, status=source["status"], claims=claims,
                                         evidence=evidence, images=blobs)
        self._adapter_mod = adapter_mod
        self.packet_meta = self.packet.provenance()
        self.packet_meta["source_record_sha256"] = config.canonical_sha256(source)
        base = adapter_mod.render_request(self.packet, "without").prompt
        note = "\n\nThe page images are attached in the order of `evidence`." if attached else ""
        skills_note = ""
        if self.staged:
            skills_note = "\n\n" + prompts.skills_block(self.staged, self.oracle_skill).strip() + (
                "\nReading a skill file with the bash tool is the one permitted tool use.")
        if not self.images_enabled:
            attached = []
            note = "\n\nPage images are not attached in this run."
        return base + note + skills_note, attached

    # -- execution -----------------------------------------------------------
    def execute(self) -> dict:
        started = time.monotonic()
        record = self._base_record()
        result = AdapterResult()
        exit_code = None
        timed_out = False
        try:
            prompt, attached, tools = self._setup()
            record["audience"] = self.audience
            spec = self.spec
            self.tracer.emit("loop", "run_start", stage=spec.stage, model=spec.model["name"],
                             model_id=spec.model["model_id"], harness=spec.model["harness"],
                             images=self.images_enabled, skills_mode=spec.skills_mode, audience=self.audience,
                             budget=self.service.ctx.budget, tools=list(tools),
                             skills=[s.describe() for s in self.staged], seed=spec.seed,
                             prompt_sha256=sha256_text(prompt), **self.packet_meta)
            self.tracer.emit("loop", "prompt", text=prompt, text_sha256=sha256_text(prompt),
                             images=[a.trace() for a in attached])

            if spec.stage == "render" and self.source["status"] == "insufficient":
                # Carry a source abstention unchanged. It has no facts to rewrite.
                record["carried_abstention"] = True
                result = AdapterResult(final_text='{"status":"insufficient","claims":[]}')
                exit_code = 0
            else:
                socket_path = None
                if tools:
                    self.socket_dir = _runtime_dir()
                    self.service.ctx.enabled_tools = tuple(tools)
                    self.server = ToolServer(self.service, self.socket_dir / "tools.sock").start()
                    socket_path = self.server.socket_path
                adapter = self._adapter(spec.model["harness"])
                job = Job(prompt=prompt, images=attached, workspace=self.workspace, state_dir=self.state_dir,
                          socket_path=socket_path, tools=tuple(tools), skills=self.staged, model=spec.model,
                          budget=self.service.ctx.budget, seed=spec.seed)
                launch = adapter.launch(job)
                exit_code, timed_out = self._run_process(adapter, launch)
                result = adapter.result()
                self.model_reported = result.model_reported
        except SourceNotCompleted as exc:
            record.update(error_type="source_not_completed", error=str(exc))
            if exc.reason:
                record["source_error_type"] = exc.reason
        except (skills_mod.SkillError, config.ConfigError) as exc:
            record.update(error_type="configuration", error=str(exc))
        except ValueError as exc:
            record.update(error_type="invalid_input", error=str(exc))
        except Exception as exc:
            record.update(error_type="harness_error", error=f"{type(exc).__name__}: {exc}")
        else:
            self._finish(record, result, exit_code, timed_out)
        if record["error"]:
            self.tracer.emit("loop", "error", where="loop", message=record["error"])
        record["elapsed_seconds"] = round(time.monotonic() - started, 3)
        self._finalise(record, result)
        return record

    def _run_process(self, adapter, launch) -> tuple[int | None, bool]:
        budget = self.spec.budget
        stderr_path = self.state_dir / "harness.stderr.log"
        with open(stderr_path, "wb") as stderr:
            proc = subprocess.Popen(launch.argv, cwd=launch.cwd, env=launch.env, stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, stderr=stderr, start_new_session=True)
            started = time.monotonic()
            deadline = started + budget["wall_clock_s"]
            self.service.ctx.deadline = deadline
            self.tracer.emit("loop", "harness_start", argv=launch.argv_logged or launch.argv, pid=proc.pid,
                             wall_clock_s=budget["wall_clock_s"])

            def feed() -> None:
                try:
                    if launch.stdin is not None:
                        proc.stdin.write(launch.stdin.encode("utf-8"))
                    proc.stdin.close()
                except OSError:
                    pass

            def read() -> None:
                for raw in proc.stdout:
                    try:
                        adapter.handle_line(raw.decode("utf-8", "replace"), self._emit_adapter)
                    except Exception as exc:  # a parser bug must not lose the run
                        self.tracer.emit("loop", "error", where="adapter_parser", message=f"{type(exc).__name__}: {exc}")

            feeder = threading.Thread(target=feed, daemon=True)
            reader = threading.Thread(target=read, daemon=True)
            feeder.start()
            reader.start()
            timed_out = False
            try:
                proc.wait(timeout=budget["wall_clock_s"])
            except subprocess.TimeoutExpired:
                timed_out = True
                self.tracer.emit("loop", "budget", kind="wall_clock", used=round(time.monotonic() - started, 3),
                                 limit=budget["wall_clock_s"], exhausted=True)
                self.tracer.emit("loop", "abort", reason="wall_clock",
                                 detail=f"harness stopped after {budget['wall_clock_s']} s")
                self._kill(proc, signal.SIGTERM)
                try:
                    proc.wait(timeout=budget["kill_grace_s"])
                except subprocess.TimeoutExpired:
                    self._kill(proc, signal.SIGKILL)
                    proc.wait()
            finally:
                # Children that outlive the harness (MCP front end, sandboxed commands) are stopped too.
                self._kill(proc, signal.SIGKILL)
            reader.join(timeout=30)
            self.tracer.emit("loop", "harness_end", exit_code=proc.returncode,
                             duration_s=round(time.monotonic() - started, 3))
        return proc.returncode, timed_out

    @staticmethod
    def _kill(proc, sig) -> None:
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass

    def _finish(self, record: dict, result: AdapterResult, exit_code, timed_out: bool) -> None:
        stage = self.spec.stage
        if timed_out:
            record.update(error_type="timeout", error=f"wall-clock limit of {self.spec.budget['wall_clock_s']} s reached")
            return
        if result.error:
            record.update(error_type=result.error_type or "harness_error", error=result.error)
            return
        if exit_code not in (0, None) and not result.final_text:
            record.update(error_type="harness_error", error=f"harness exited with status {exit_code}")
            return
        if not result.final_text.strip():
            record.update(error_type="empty_output", error="the model produced no final message")
            return
        if stage == "render":
            text, fenced = prompts.strip_fence(result.final_text)
            try:
                parsed = self._adapter_mod.parse_render(self.packet, text)
            except (ValueError, KeyError, TypeError) as exc:
                record.update(error_type="format", error=f"render rejected: {type(exc).__name__}: {exc}")
                record["parse_status"] = "rejected"
                return
            record.update(status=parsed["status"], claims=parsed["claims"],
                          parse_status="ok_fence_stripped" if fenced else "ok",
                          review_flags=self._adapter_mod.review_flags(self.packet, parsed))
            return
        parsed = prompts.strict_final(result.final_text)
        record["parse_status"] = parsed["parse_status"]
        if parsed["parse_status"] in ("unparsed", "inconsistent"):
            record.update(error_type="format", error=f"final message is {parsed['parse_status']}")
            return
        record.update(status=parsed["status"], claims=parsed["claims"])

    def _finalise(self, record: dict, result: AdapterResult) -> None:
        summary = self.service.summary() if self.service else {}
        record.update(self._skill_meta())
        record.update({k: summary.get(k) for k in ("tool_calls", "searches_used", "search_limit", "images_delivered")})
        record["prompt_images"] = self.prompt_images
        record["retrieval_seconds"] = round(self.retrieval_s, 3)
        record["foreign_tool_calls"] = self.foreign_calls
        record["usage"] = scrub(result.usage) or None
        record["model_reported"] = self.model_reported
        record["raw_output"] = result.final_text
        record["raw_output_sha256"] = sha256_text(result.final_text or "")
        if self.spec.stage == "render" and self.source:
            record["source_run_id"] = self.source.get("run_id")
            record["source_record_sha256"] = config.canonical_sha256(self.source)
        cited = [p for c in record["claims"] for p in c["pages"]]
        cited = list(dict.fromkeys(cited))
        if self.packet is not None:
            record.update({k: self.packet_meta[k] for k in ("evidence_sha256", "claims_sha256", "packet_sha256")})
            record["pages_unseen"] = list((self.source or {}).get("pages_unseen", []))
            record["pages_unknown"] = list((self.source or {}).get("pages_unknown", []))
        else:
            seen = set(self.provided_pages) | set(summary.get("pages_read") or [])
            if self.service:
                for entry in self.service.ctx.state.search_log:
                    seen.update(entry["page_ids"])
            evidence = []
            for page_id in cited:
                page = self.corpus.get_page(page_id) if self.corpus else None
                evidence.append({"page_id": page_id, "image_sha256": page.image_sha256 if page else None,
                                 "text_sha256": sha256_text(page.content_md) if page else None})
            record["claims_sha256"] = config.canonical_sha256(record["claims"])
            record["evidence_sha256"] = config.canonical_sha256(evidence) if evidence else None
            record["pages_unknown"] = [e["page_id"] for e in evidence if e["image_sha256"] is None and self.corpus]
            record["pages_unseen"] = [p for p in cited if p not in seen]
        record["trace"] = str(self.tracer.path.relative_to(self.spec.run_dir))
        self.tracer.emit("loop", "final", status=record["status"], claims=record["claims"],
                         error_type=record["error_type"], parse_status=record.get("parse_status"),
                         skill=record["skill"], skills_loaded=record["skills_loaded"],
                         skill_arm=record["skill_arm"], skill_selection=record["skill_selection"],
                         raw_output=result.final_text)
        self.tracer.emit("loop", "run_end", status=record["status"], duration_s=record["elapsed_seconds"])
        self._cleanup()

    def _cleanup(self) -> None:
        if self.server is not None:
            self.server.stop()
        if self.socket_dir is not None:
            shutil.rmtree(self.socket_dir, ignore_errors=True)
        if self.watcher is not None:
            self.watcher.close()
        if self.retrieval is not None:
            self.retrieval.close()
        if self.corpus is not None:
            self.corpus.close()
        self.tracer.close()


class SourceNotCompleted(Exception):
    def __init__(self, message, *, reason=None):
        super().__init__(message)
        self.reason = reason


# -- run level -----------------------------------------------------------------
def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def hardware() -> dict:
    info = {"platform": platform.platform(), "machine": platform.machine(), "cpu_count": os.cpu_count(),
            "python": platform.python_version()}
    try:
        with open("/proc/meminfo") as handle:
            info["mem_total_kb"] = int(handle.readline().split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return info


def run(spec: RunSpec, questions: list[dict], *, benchmark_path: str | Path | None = None,
        sources: dict[str, dict] | None = None, jobs: int = 1, source_path: str | Path | None = None) -> dict:
    """Run all questions and write manifest.json, responses.jsonl and traces/."""
    if spec.stage not in config.STAGES:
        raise config.ConfigError(f"unknown stage: {spec.stage}")
    if spec.skills_mode not in SKILL_MODES:
        raise config.ConfigError(f"skills mode must be one of {sorted(SKILL_MODES)}")
    ids = [str(q.get("question_id")) for q in questions]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate question_id in the benchmark file")
    spec.run_dir.mkdir(parents=True, exist_ok=False)   # a run directory is never reused
    adapter = get_adapter(spec.model["harness"])
    manifest = {
        "run_id": spec.run_id, "state": "running", "started": utc_now(), "finished": None,
        "stage": spec.stage, "images": spec.images, "skills_mode": spec.skills_mode,
        "model": {k: v for k, v in spec.model.items() if not k.startswith("_")},
        "model_file": {"path": spec.model.get("_file"), "sha256": spec.model.get("_sha256")},
        "budget": spec.budget, "budget_sha256": config.canonical_sha256(spec.budget),
        "seed": spec.seed, "jobs": jobs,
        "benchmark": {"path": str(benchmark_path) if benchmark_path else None,
                      "sha256": sha256_file(benchmark_path) if benchmark_path else None, "questions": len(questions)},
        "source_responses": {"path": str(source_path), "sha256": sha256_file(source_path)} if source_path else None,
        "corpus": {"path": str(spec.corpus_path), "sha256": sha256_file(spec.corpus_path)}
        if spec.corpus_path and spec.stage != "s0" else None,
        "retrieval": {"command": spec.retrieval_cmd, "mode": spec.retrieval_mode}
        if spec.stage in ("s1", "s2", "s3") else None,
        "skills": [s.describe() for s in skills_mod.discover(spec.skills_dir).values()]
        if spec.skills_mode != "off" else [],
        "prompts_sha256": sha256_file(Path(prompts.__file__)),
        "git": config.git_commit(), "hardware": hardware(), "harness_versions": {},
        "counts": {}, "aborted": [], "extra": spec.extra,
    }
    frozen_path = config.REPO_ROOT / "step2/s4_combined_search/FROZEN.yaml"
    if manifest["retrieval"] and frozen_path.is_file():
        manifest["retrieval"]["frozen_sha256"] = sha256_file(frozen_path)
    manifest_path = spec.run_dir / "manifest.json"

    def write_manifest() -> None:
        tmp = manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(scrub(manifest), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, manifest_path)

    write_manifest()
    lock = threading.Lock()
    responses_path = spec.run_dir / "responses.jsonl"
    counts: dict[str, int] = {}

    def one(question: dict) -> dict:
        qid = str(question.get("question_id"))
        try:
            record = QuestionRun(spec, question, (sources or {}).get(qid)).execute()
        except Exception as exc:   # setup failures before a trace exists
            record = {"question_id": qid, "model": spec.model["name"], "model_family": spec.model["model_family"],
                      "run_id": spec.run_id, "stage": spec.stage, "status": "error", "claims": [],
                      "error_type": "harness_error", "error": f"{type(exc).__name__}: {exc}", "elapsed_seconds": 0.0}
        with lock:
            with open(responses_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(scrub(record), ensure_ascii=False) + "\n")
            key = record["status"] if record["status"] != "error" else f"error:{record.get('error_type')}"
            counts[key] = counts.get(key, 0) + 1
            if record["status"] == "error":
                manifest["aborted"].append({"question_id": qid, "error_type": record.get("error_type")})
        return record

    started = time.monotonic()
    interrupted = False
    try:
        if jobs <= 1:
            records = [one(q) for q in questions]
        else:
            with ThreadPoolExecutor(max_workers=jobs) as pool:
                records = list(pool.map(one, questions))
    except KeyboardInterrupt:
        interrupted, records = True, []
    sealed_search = (manifest["retrieval"] or {}).get("frozen_sha256")
    if sealed_search and (not frozen_path.is_file() or sealed_search != sha256_file(frozen_path)):
        interrupted = True
        manifest["interruption"] = "search_configuration_changed"
    manifest.update(state="interrupted" if interrupted else "completed", finished=utc_now(),
                    runtime_seconds=round(time.monotonic() - started, 3), counts=counts,
                    harness_versions=adapter.versions())
    manifest["outputs_sha256"] = {
        str(f.relative_to(spec.run_dir)): sha256_file(f)
        for f in [responses_path, *sorted((spec.run_dir / "traces").glob("*.jsonl"))]
        if f.is_file() and not f.is_symlink()
    }
    write_manifest()
    return {"manifest": manifest, "records": records}
