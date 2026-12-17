"""Tool service: the single place where tools run, budgets count and calls are traced.

The harness loop creates one service per question and serves it on a Unix
domain socket inside the per-question state directory. Front ends (the MCP
server used by Codex and Pi, the native Qwen-Agent tool classes) forward calls
unchanged. Because state lives here, restarting a front end cannot reset the
search budget, and every harness is measured by the same instrument.

Wire protocol: one JSON object per line in each direction.

    -> {"op": "list"}
    <- {"ok": true, "tools": [{"name", "description", "parameters"}, ...]}

    -> {"op": "call", "tool": "read_page", "arguments": {...}, "client": "mcp"}
    <- {"ok": true, "is_error": false,
        "content": [{"type": "text", "text": "..."},
                    {"type": "image", "path": "/abs/file.png", "mime": "image/png"}]}
"""
from __future__ import annotations

import json
import os
import socketserver
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..harness.tracer import sha256_text
from . import TOOL_NAMES, ToolResult, bash, read_page, render, search_corpus

MODULES = {search_corpus.NAME: search_corpus, read_page.NAME: read_page, bash.NAME: bash}


@dataclass
class ToolState:
    searches_used: int = 0
    calls: int = 0
    search_log: list = field(default_factory=list)
    pages_read: list = field(default_factory=list)
    skills_loaded: list = field(default_factory=list)   # ordered, unique skill names
    images_delivered: int = 0


class _NullWatcher:
    def drain(self):
        return []


class ToolContext:
    """Everything a tool may touch. Holds no question text and no reference data."""

    def __init__(self, *, corpus, retrieval, sandbox, budget: dict, images_enabled: bool, workspace,
                 delivery_dir, tracer, enabled_tools=TOOL_NAMES, skill_watcher=None, deadline: float | None = None,
                 render_skills=None):
        self.corpus = corpus
        self.retrieval = retrieval
        self.sandbox = sandbox
        self.budget = budget
        self.images_enabled = images_enabled
        self.workspace = Path(workspace)
        self.delivery_dir = Path(delivery_dir)
        self.tracer = tracer
        self.enabled_tools = tuple(t for t in TOOL_NAMES if t in enabled_tools)
        self.render_skills = render_skills
        if render_skills is not None:
            self.enabled_tools = ("bash",) if render_skills else ()
        self.skill_watcher = skill_watcher or _NullWatcher()
        self.deadline = deadline          # time.monotonic() value of the wall-clock limit
        self.state = ToolState()

    def remaining_s(self) -> float | None:
        return None if self.deadline is None else self.deadline - time.monotonic()

    def trace(self, type: str, **fields) -> None:
        if self.tracer is not None:
            self.tracer.emit("tools", type, **fields)


class ToolService:
    def __init__(self, ctx: ToolContext):
        self.ctx = ctx
        self._modules = MODULES if ctx.render_skills is None else {"bash": render}
        self._lock = threading.Lock()

    def specs(self) -> list[dict]:
        return [self._modules[name].spec(self.ctx) for name in self.ctx.enabled_tools]

    def call(self, tool: str, arguments, client: str = "direct") -> ToolResult:
        """Run one tool call. Calls are serialised; the trace order is the execution order."""
        with self._lock:
            ctx = self.ctx
            ctx.state.calls += 1
            call_id = f"t{ctx.state.calls:04d}"
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments) if arguments.strip() else {}
                except ValueError:
                    arguments = {"_unparsed": arguments}
            if not isinstance(arguments, dict):
                arguments = {"_unparsed": arguments}
            ctx.trace("tool_call", call_id=call_id, name=tool, arguments=arguments, client=client)
            started = time.monotonic()
            if tool not in ctx.enabled_tools:
                result = ToolResult(f"Tool {tool!r} is not available in this run. "
                                    f"Available tools: {', '.join(ctx.enabled_tools) or 'none'}.", status="refused")
            elif "_unparsed" in arguments:
                result = ToolResult("Tool arguments must be a JSON object.", status="error")
            else:
                try:
                    result = self._modules[tool].run(ctx, arguments)
                except Exception as exc:  # a tool bug must not take the harness down
                    result = ToolResult(f"{tool} failed internally: {type(exc).__name__}: {exc}", status="error",
                                        meta={"internal_error": True})
            for access in result.meta.get("skill_access", []):
                skill = access["skill"]
                if access["file"] == "SKILL.md" and skill not in ctx.state.skills_loaded:
                    ctx.state.skills_loaded.append(skill)
                ctx.trace("skill_loaded", skill=access["skill"], file=access["file"], via=tool, call_id=call_id)
            ctx.state.images_delivered += len(result.images)
            ctx.trace("tool_result", call_id=call_id, name=tool, status=result.status,
                      duration_s=round(time.monotonic() - started, 3), text=result.text,
                      text_sha256=sha256_text(result.text), images=[img.trace() for img in result.images],
                      **{k: v for k, v in result.meta.items() if k != "skill_access"})
            # Emit only display-safe facts. Do not send queries, OCR, tool arguments or trace text.
            report = getattr(ctx, "progress", None)
            if report and result.status == "ok":
                if tool in ("search_corpus", "read_page"):
                    event = {"tool": tool, "pages": []}
                    if tool == "search_corpus":
                        ids = result.meta.get("page_ids", [])
                        event.update(hits=len(ids), initial=client == "stage")
                    else:
                        ids = [result.meta["page_id"]]
                        event.update(image=bool(result.images),
                                     crop=bool(result.images and arguments.get("crop")),
                                     adjacent=len(result.meta.get("neighbors_returned", [])))
                    # Resolve only the first three public page labels. These are
                    # candidates, not citations. A missing label cannot break a tool.
                    for pid in ids[:3]:
                        try:
                            page = ctx.corpus.get_page(pid)
                            if page and page.doc_type == "guideline":
                                event["pages"].append({
                                    "title": (page.title or page.family_label or "")[:300],
                                    "sheet": page.page_num,
                                    "year": page.year,
                                })
                        except Exception:
                            continue
                    report(event)
                for access in result.meta.get("skill_access", []):
                    report({"tool": "skill", "name": access["skill"]})
            return result

    def summary(self) -> dict:
        state = self.ctx.state
        return {"tool_calls": state.calls, "searches_used": state.searches_used,
                "search_limit": self.ctx.budget["search"]["calls"], "pages_read": list(state.pages_read),
                "skills_loaded": list(state.skills_loaded), "images_delivered": state.images_delivered}


def encode_result(result: ToolResult) -> dict:
    content: list[dict] = [{"type": "text", "text": result.text}]
    for image in result.images:
        content.append({"type": "image", "path": image.path, "mime": image.mime})
    return {"ok": True, "is_error": result.is_error, "content": content}


class _Handler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        service: ToolService = self.server.service  # type: ignore[attr-defined]
        for raw in self.rfile:
            line = raw.decode("utf-8", "replace").strip()
            if not line:
                continue
            try:
                request = json.loads(line)
                op = request.get("op")
                if op == "list":
                    reply = {"ok": True, "tools": service.specs()}
                elif op == "call":
                    result = service.call(str(request.get("tool")), request.get("arguments") or {},
                                          client=str(request.get("client") or "socket"))
                    reply = encode_result(result)
                else:
                    reply = {"ok": False, "error": f"unknown op: {op!r}"}
            except Exception as exc:
                reply = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            try:
                self.wfile.write((json.dumps(reply, ensure_ascii=False) + "\n").encode("utf-8"))
                self.wfile.flush()
            except OSError:
                return


class _Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True


class ToolServer:
    """Serves a :class:`ToolService` on a Unix socket in a background thread."""

    def __init__(self, service: ToolService, socket_path: str | Path):
        self.socket_path = str(socket_path)
        if len(self.socket_path.encode()) > 100:
            raise OSError(f"socket path too long for AF_UNIX ({len(self.socket_path)} bytes): {self.socket_path}")
        if os.path.exists(self.socket_path):
            os.unlink(self.socket_path)
        self._server = _Server(self.socket_path, _Handler)
        self._server.service = service  # type: ignore[attr-defined]
        os.chmod(self.socket_path, 0o600)
        self._thread = threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)

    def start(self) -> "ToolServer":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        if os.path.exists(self.socket_path):
            os.unlink(self.socket_path)
