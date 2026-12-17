"""Client of the external retrieval program (the frozen search of step 2).

The harness never imports retrieval code. It starts the configured command as
a subprocess, hands it one query and reads back ranked page ids.

Contract
--------
Request, one JSON object on standard input (UTF-8, terminated by a newline)::

    {"query": "<free text>", "k": 10}

If an argument of the command contains ``{query}`` or ``{k}``, the values are
substituted there as well (for programs that only read their command line).

Response on standard output, best ranked first, in any of these forms::

    {"page_ids": ["p1", "p2", ...]}
    {"results": [{"page_id": "p1", "score": 12.3}, ...]}
    ["p1", "p2", ...]        or        [{"page_id": "p1", "score": 12.3}, ...]
    p1<newline>p2<newline>...          (optionally "p1<TAB>score")

Exit status 0 means success. Anything written to standard error is kept in the
trace of a failed call. The harness truncates to ``k`` entries and removes
duplicates while preserving rank order.

Modes
-----
``oneshot`` (default) starts the command once per query.
``server`` starts it once per question and exchanges one request line and one
response line per query; use it when the program loads large models.

The subprocess receives a minimal environment (``PATH``, ``HOME``, ``LANG``
and the variables listed in ``pass_env``); it sees neither the question
record nor any reference data.
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import threading
from dataclasses import dataclass


class RetrievalError(RuntimeError):
    pass


@dataclass
class Hit:
    page_id: str
    score: float | None = None


def parse_ranking(text: str) -> list[Hit]:
    text = text.strip()
    if not text:
        return []
    data = None
    if text[0] in "[{":
        try:
            data = json.loads(text)
        except ValueError:
            # A server may print log lines first; take the last JSON line.
            for line in reversed(text.splitlines()):
                line = line.strip()
                if line[:1] in "[{":
                    try:
                        data = json.loads(line)
                        break
                    except ValueError:
                        continue
    if isinstance(data, dict):
        data = data.get("page_ids", data.get("results", data.get("hits")))
        if data is None:
            raise RetrievalError("retrieval response object has neither 'page_ids' nor 'results'")
    hits: list[Hit] = []
    if isinstance(data, list):
        for item in data:
            if isinstance(item, str):
                hits.append(Hit(item))
            elif isinstance(item, dict) and "page_id" in item:
                score = item.get("score")
                hits.append(Hit(str(item["page_id"]), float(score) if isinstance(score, (int, float)) else None))
            elif isinstance(item, (list, tuple)) and item:
                score = item[1] if len(item) > 1 and isinstance(item[1], (int, float)) else None
                hits.append(Hit(str(item[0]), score))
            else:
                raise RetrievalError(f"unrecognised retrieval result entry: {item!r}")
    else:
        for line in text.splitlines():
            parts = line.strip().split()
            if not parts:
                continue
            score = None
            if len(parts) > 1:
                try:
                    score = float(parts[1])
                except ValueError:
                    score = None
            hits.append(Hit(parts[0], score))
    seen: set[str] = set()
    unique = []
    for hit in hits:
        if hit.page_id not in seen:
            seen.add(hit.page_id)
            unique.append(hit)
    return unique


class RetrievalClient:
    def __init__(self, command: str | list[str], mode: str = "oneshot", timeout_s: float = 120,
                 cwd: str | None = None, pass_env: tuple[str, ...] = ()):
        self.argv = shlex.split(command) if isinstance(command, str) else list(command)
        if not self.argv:
            raise RetrievalError("empty retrieval command")
        if mode not in ("oneshot", "server"):
            raise RetrievalError(f"unknown retrieval mode: {mode}")
        self.mode = mode
        self.timeout_s = timeout_s
        self.cwd = cwd
        self.env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG", "LC_ALL", *pass_env) if k in os.environ}
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()

    def describe(self) -> dict:
        return {"argv": self.argv, "mode": self.mode, "timeout_s": self.timeout_s, "cwd": self.cwd}

    def search(self, query: str, k: int) -> list[Hit]:
        with self._lock:
            if self.mode == "server":
                hits = self._search_server(query, k)
            else:
                hits = self._search_oneshot(query, k)
        return hits[:k]

    def _search_oneshot(self, query: str, k: int) -> list[Hit]:
        argv = [a.replace("{query}", query).replace("{k}", str(k)) for a in self.argv]
        request = json.dumps({"query": query, "k": k}, ensure_ascii=False) + "\n"
        try:
            done = subprocess.run(argv, input=request, capture_output=True, text=True, timeout=self.timeout_s,
                                  cwd=self.cwd, env=self.env)
        except subprocess.TimeoutExpired as exc:
            raise RetrievalError(f"retrieval program exceeded {self.timeout_s:.0f} s") from exc
        except OSError as exc:
            raise RetrievalError(f"retrieval program could not be started: {exc}") from exc
        if done.returncode != 0:
            raise RetrievalError(f"retrieval program exited with {done.returncode}: {done.stderr.strip()[-2000:]}")
        return parse_ranking(done.stdout)

    def _search_server(self, query: str, k: int) -> list[Hit]:
        if self._proc is None or self._proc.poll() is not None:
            try:
                self._proc = subprocess.Popen(self.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                              stderr=subprocess.DEVNULL, text=True, cwd=self.cwd, env=self.env)
            except OSError as exc:
                raise RetrievalError(f"retrieval program could not be started: {exc}") from exc
        proc = self._proc
        result: dict = {}

        def exchange() -> None:
            try:
                proc.stdin.write(json.dumps({"query": query, "k": k}, ensure_ascii=False) + "\n")
                proc.stdin.flush()
                result["line"] = proc.stdout.readline()
            except (OSError, ValueError) as exc:
                result["error"] = exc

        worker = threading.Thread(target=exchange, daemon=True)
        worker.start()
        worker.join(self.timeout_s)
        if worker.is_alive():
            proc.kill()
            self._proc = None
            raise RetrievalError(f"retrieval server exceeded {self.timeout_s:.0f} s")
        if "error" in result or not result.get("line"):
            self._proc = None
            raise RetrievalError(f"retrieval server closed the connection: {result.get('error', 'no output')}")
        return parse_ranking(result["line"])

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            try:
                proc.stdin.close()
                proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                proc.kill()
