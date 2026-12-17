"""S6 · Shared helpers: paths, hashing, run directories and the OpenRouter client.

Paths, hashing, run directories, and a small finite OpenRouter client.
The API key is read from OPENROUTER_API_KEY or a git-ignored .env at call time, is never
logged, and is never written to any artifact.
"""
from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import hashlib
import html
import json
import os
import pathlib
import platform
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Iterable

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[2]  # repository root, same as core.paths.ROOT
DATA = REPO / "data"

BRINK_TSV = REPO / "step1/s6_question_set/stage1_sources/source1_brink/data/val_cleaned_final_with_complexity.tsv"
BRINK_RESOLVED = REPO / "build/brink/resolved_candidates.jsonl"
KG_ZIP = DATA / "guidelinekg/GuideLineKG_step5.zip"
OCR_ROOT = DATA / "ocr"
OCR_MANIFEST = OCR_ROOT / "INPUT_MANIFEST.json"
IMAGES = DATA / "images"
STYLE_DOCX = REPO / "build" / "inputs" / "doctor.docx"
BUILD_Q = REPO / "build" / "questions"
RUNS = REPO / "runs"
PROTOCOL = REPO / "protocols" / "P1-questions.md"

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"


# ---------------------------------------------------------------- basics
def utcnow() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_text(s: str) -> str:
    return sha256_bytes(s.encode("utf-8"))


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    if not pathlib.Path(path).exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: pathlib.Path, rows: Iterable[dict[str, Any]], *, overwrite: bool = False) -> None:
    path = pathlib.Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(tmp, path)


def write_json(path: pathlib.Path, obj: Any, *, overwrite: bool = False) -> None:
    path = pathlib.Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


_NORM_RE = re.compile(r"[^a-z0-9]+")
_TAG_RE = re.compile(r"<[^>]+>")


def norm_text(s: str) -> str:
    """Lower-case alphanumeric normalisation used for lexical comparisons."""
    s = _TAG_RE.sub(" ", html.unescape(s or ""))
    s = s.replace("≥", " ge ").replace("≤", " le ")
    return _NORM_RE.sub(" ", s.lower()).strip()


def shingle_recall(needle: str, haystack_norm: str, n: int = 5) -> float:
    """Share of word n-grams of `needle` found in an already normalised haystack."""
    toks = norm_text(needle).split()
    if not toks:
        return 0.0
    if len(toks) < n:
        return 1.0 if " ".join(toks) in haystack_norm else 0.0
    grams = [" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)]
    return sum(g in haystack_norm for g in grams) / len(grams)


# ---------------------------------------------------------------- runs
def git_state() -> dict[str, Any]:
    def run(*a: str) -> str:
        try:
            return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception as e:  # pragma: no cover
            return f"unavailable: {e}"

    status = run("status", "--porcelain")
    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(status), "untracked_or_modified": status.splitlines()}


def code_hashes() -> dict[str, str]:
    """SHA-256 of every S6 source file, keyed by its path inside s6_question_set."""
    s6 = HERE.parent
    return {p.relative_to(s6).as_posix(): sha256_file(p) for p in sorted(s6.rglob("*.py")) if "__pycache__" not in p.parts}


def hardware() -> dict[str, Any]:
    return {"platform": platform.platform(), "python": platform.python_version(),
            "machine": platform.machine(), "cpu_count": os.cpu_count(),
            "note": "LLM inference is remote (OpenRouter); local hardware runs orchestration only."}


def new_run_dir(tag: str) -> pathlib.Path:
    rid = "questions-" + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + tag
    d = RUNS / rid
    d.mkdir(parents=True, exist_ok=False)
    return d


class StageTimer:
    """Appends stage start/end/exception records to <run>/timings.jsonl."""

    def __init__(self, run_dir: pathlib.Path, stage: str, params: dict[str, Any] | None = None):
        self.run_dir, self.stage, self.params = pathlib.Path(run_dir), stage, params or {}

    def __enter__(self):
        self.t0 = time.time()
        self.started = utcnow()
        return self

    def __exit__(self, et, ev, tb):
        rec = {"stage": self.stage, "started": self.started, "ended": utcnow(),
               "seconds": round(time.time() - self.t0, 3), "params": self.params,
               "aborted": et is not None, "error": repr(ev) if ev else None}
        with open(self.run_dir / "timings.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
        return False


# ---------------------------------------------------------------- OpenRouter
def _load_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY")
    if key:
        return key
    # Fallback: a git-ignored .env in the repository root. Never commit it.
    for env in (REPO / ".env",):
        if env.exists():
            for line in env.read_text(encoding="utf-8").splitlines():
                if line.startswith("OPENROUTER_API_KEY="):
                    return line.split("=", 1)[1].strip().strip("'\"")
    raise RuntimeError("OPENROUTER_API_KEY not available")


def fetch_model_metadata(model_ids: Iterable[str]) -> dict[str, Any]:
    """Public catalogue snapshot (no key). Records the dated canonical slug as revision."""
    want = set(model_ids)
    req = urllib.request.Request(OPENROUTER_MODELS_URL, headers={"User-Agent": "research-client"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.loads(r.read().decode("utf-8"))["data"]
    out = {}
    for m in data:
        if m["id"] in want:
            out[m["id"]] = {k: m.get(k) for k in ("id", "canonical_slug", "hugging_face_id", "is_open_weight", "created",
                                                  "context_length", "knowledge_cutoff", "reasoning", "default_parameters")}
    out["_missing"] = sorted(want - set(out))
    out["_fetched"] = utcnow()
    return out


Transport = Callable[[dict[str, Any], float], tuple[int, dict[str, Any]]]


def http_transport(body: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(
        OPENROUTER_URL, data=json.dumps(body).encode("utf-8"), method="POST",
        headers={"Authorization": "Bearer " + _load_key(), "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        txt = e.read().decode("utf-8", "replace")
        try:
            return e.code, json.loads(txt)
        except Exception:
            return e.code, {"error": {"message": txt[:2000]}}


def extract_json(text: str) -> dict[str, Any] | None:
    """Parse the first JSON object in a model reply (tolerates code fences)."""
    if not text:
        return None
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        v = json.loads(t)
        return v if isinstance(v, dict) else None
    except Exception:
        pass
    start = t.find("{")
    while start != -1:
        depth, instr, esc = 0, False, False
        for i in range(start, len(t)):
            c = t[i]
            if instr:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    instr = False
            elif c == '"':
                instr = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        v = json.loads(t[start : i + 1])
                        if isinstance(v, dict):
                            return v
                    except Exception:
                        pass
                    break
        start = t.find("{", start + 1)
    return None


_BILLING_KEY = re.compile(r"(?i)cost|price|pricing|billing|credit|byok|spend|charge")


def strip_billing(obj: Any) -> Any:
    """Recursively drop every cost/price/billing field from a provider response.
    Token counts stay; no monetary value is stored anywhere in a run."""
    if isinstance(obj, dict):
        return {k: strip_billing(v) for k, v in obj.items() if not _BILLING_KEY.search(str(k))}
    if isinstance(obj, list):
        return [strip_billing(v) for v in obj]
    return obj


class LLMClient:
    """Finite, logged, resumable chat-completion client.

    Every attempt is appended to `raw_path` (request body, full response, status,
    latency). A request id that already has a successful record is not re-sent.
    """

    def __init__(self, raw_path: pathlib.Path, *, seed: int, max_workers: int = 4, max_attempts: int = 4,
                 timeout: float = 180.0, max_requests: int = 2000, transport: Transport | None = None,
                 data_collection: str = "deny"):
        self.raw_path = pathlib.Path(raw_path)
        self.raw_path.parent.mkdir(parents=True, exist_ok=True)
        self.seed, self.max_workers, self.max_attempts = seed, max_workers, max_attempts
        self.timeout, self.max_requests = timeout, max_requests
        self.transport = transport or http_transport
        self.data_collection = data_collection
        self._lock = threading.Lock()
        self._sent = 0
        self._done: dict[str, dict[str, Any]] = {}
        for r in read_jsonl(self.raw_path):
            if r.get("ok"):
                self._done[r["request_id"]] = r

    def body(self, model: str, messages: list[dict[str, str]], *, max_tokens: int, reasoning_effort: str | None,
             json_mode: bool = True) -> dict[str, Any]:
        b: dict[str, Any] = {"model": model, "messages": messages, "temperature": 0, "seed": self.seed,
                             "max_tokens": max_tokens,
                             "provider": {"data_collection": self.data_collection}}
        if reasoning_effort:
            b["reasoning"] = {"effort": reasoning_effort}
        if json_mode:
            b["response_format"] = {"type": "json_object"}
        return b

    def _one(self, request_id: str, body: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
        if request_id in self._done:
            return self._done[request_id]
        rec: dict[str, Any] = {}
        body = dict(body)
        escalated = False
        for attempt in range(1, self.max_attempts + 1):
            with self._lock:
                exhausted = self._sent >= self.max_requests
                if not exhausted:
                    self._sent += 1
            if exhausted:
                rec = {"request_id": request_id, "ok": False, "status": None, "attempt": attempt,
                       "error": "max_requests budget exhausted", "meta": meta, "ts": utcnow()}
                self._append(rec)
                return rec
            t0 = time.time()
            try:
                status, resp = self.transport(body, self.timeout)
                resp = strip_billing(resp)
                err = None
            except Exception as e:  # network errors, timeouts
                status, resp, err = None, {}, repr(e)
            content = None
            try:
                content = resp["choices"][0]["message"].get("content")
            except Exception:
                pass
            ok = status == 200 and bool(content) and "error" not in resp
            rec = {"request_id": request_id, "ok": ok, "status": status, "attempt": attempt, "error": err,
                   "seconds": round(time.time() - t0, 3), "ts": utcnow(), "meta": meta,
                   "request_sha256": sha256_text(json.dumps(body, sort_keys=True, ensure_ascii=False)),
                   "request": body, "response": resp, "content": content}
            self._append(rec)
            if ok:
                with self._lock:
                    self._done[request_id] = rec
                return rec
            finish = None
            try:
                finish = resp["choices"][0].get("finish_reason")
            except Exception:
                pass
            if status == 200 and finish == "length":
                # reasoning used the whole budget: one retry with a larger budget, then give up
                if escalated:
                    break
                escalated = True
                body["max_tokens"] = int(body["max_tokens"]) * 3
                continue
            if status is not None and status < 500 and status not in (408, 429) and status != 200:
                break  # non-retryable client error
            time.sleep(min(30, 2 ** attempt))
        return rec

    def _append(self, rec: dict[str, Any]) -> None:
        if "response" in rec:
            rec["response"] = strip_billing(rec["response"])  # second guard at the write site
        with self._lock:
            with open(self.raw_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")

    def run(self, jobs: list[tuple[str, dict[str, Any], dict[str, Any]]]) -> dict[str, dict[str, Any]]:
        """jobs: (request_id, body, meta). Returns request_id -> last record."""
        out: dict[str, dict[str, Any]] = {}
        with cf.ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            futs = {ex.submit(self._one, rid, body, meta): rid for rid, body, meta in jobs}
            for fut in cf.as_completed(futs):
                out[futs[fut]] = fut.result()
        return out

    @property
    def requests_sent(self) -> int:
        return self._sent
