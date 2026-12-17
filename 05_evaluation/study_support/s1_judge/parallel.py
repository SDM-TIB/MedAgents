"""S5 · Judge · One ordered batch with a bounded number of independent question workers."""

from __future__ import annotations

import signal
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import wraps

from study_support.s1_judge import judge
from study_support.s1_judge.transport import (
    TransportInterrupted,
    check,
    models,
    profile,
    rejected,
    routes,
    verify_gemma_route,
)
from study_support.s3_scoring.core import CONFIG, checkpoint, read, require, rows, write, write_rows


def protect_segment(function):
    """Defer signals during setup and final sealing. Active workers drain through Pool.signals."""

    @wraps(function)
    def protected(*args, **kwargs):
        if threading.current_thread() is not threading.main_thread() or (
            args and getattr(args[0], "replay", None)
        ):
            return function(*args, **kwargs)

        def defer(signum, frame):
            defer.pause_pending = True

        defer.pause_pending = False
        original = {}
        try:
            for sig in (signal.SIGINT, signal.SIGTERM):
                original[sig] = signal.signal(sig, defer)
            return function(*args, **kwargs)
        finally:
            for sig, handler in original.items():
                signal.signal(sig, handler)

    return protected


def settings(provider, workers, max_calls, *, live):
    """Check all execution settings before consuming a one-time reservation."""
    require(type(workers) is int and 1 <= workers <= CONFIG["max_workers"], "Invalid worker count")
    result = {"provider": provider, "route": profile(provider), "workers": workers}
    if live:
        require(type(max_calls) is int and max_calls > 0, "Positive call limit required")
        judge.credentials(provider)
        verify_gemma_route(provider)
    return result


class Pool:
    """Only admission, the shared counters and the canonical task index need synchronization."""

    def __init__(self, folder, params, count, previous, replay):
        self.folder = folder
        self.provider = params["provider"]
        self.allowed = routes(params)
        self.registration = {k: params[k] for k in ("judge_provider", "judge_fallback", "judge_switch")}
        self.max_calls = params["max_calls"]
        self.workers = params["workers"]
        self.previous = previous
        self.replay = replay
        self.key = None if replay else judge.credentials(self.provider)
        self.condition = threading.Condition()
        self.pending_retries = 0
        self.stop = None
        self.halted = False
        self.calls = 0
        self.history = defaultdict(list)
        self.records = {}
        self.results = [None] * count
        self.positions = iter(range(count))
        self.journals = folder / "journals"
        self.journals.mkdir(mode=0o700)
        if previous:
            self._read_history(count)

    def _read_history(self, count):
        for index, row in enumerate(rows(self.previous / "raw.jsonl")):
            q = row["question_index"]
            pos = row["local_task"]
            require(
                0 <= q < count
                and index == row["task"]
                and pos == len(self.history[q])
                and row["provider"] in self.allowed
                and all(a["provider"] in self.allowed for a in row["attempts"]),
                "Inconsistent assessment journal",
            )
            previous = {**row, "task": pos}
            self.history[q].append(previous)
            self.records[q, pos] = previous
            self.calls += len(row["attempts"])
            if row["error"] in judge.HALTING:
                self.halted = True
        require(self.calls <= self.max_calls, "Recorded attempts exceed the original ceiling")

    def record(self, index, entry):
        with self.condition:
            self.records[index, entry["task"]] = entry

    def halt(self):
        with self.condition:
            self.halted = True
            self.condition.notify_all()

    def pause(self, reason):
        with self.condition:
            self.stop = self.stop or reason
            self.condition.notify_all()

    def backoff(self, change):
        with self.condition:
            self.pending_retries += change
            self.condition.notify_all()

    def admit(self, retrying):
        with self.condition:
            # One rejection should not send all the other workers straight into the same quota.
            while self.pending_retries and not (retrying or self.stop or self.halted):
                self.condition.wait(0.25)
            if self.stop:
                raise TransportInterrupted(self.stop)
            check(not self.halted, "judge_halted")
            check(self.calls < self.max_calls, "call_limit")
            self.calls += 1

    def operator_pause(self, signum, frame):
        # A signal handler must not wait on a lock potentially owned by the interrupted thread.
        self.stop = self.stop or "operator_pause"

    @contextmanager
    def signals(self):
        original = {}
        try:
            if not self.replay and threading.current_thread() is threading.main_thread():
                for sig in (signal.SIGINT, signal.SIGTERM):
                    original[sig] = signal.signal(sig, self.operator_pause)
                    if getattr(original[sig], "pause_pending", False):
                        self.stop = "operator_pause"
            yield
        finally:
            for sig, handler in original.items():
                signal.signal(sig, handler)

    def _worker(self, evaluate_one):
        try:
            while True:
                with self.condition:
                    if self.stop:
                        return
                    index = next(self.positions, None)
                if index is None:
                    return
                path = self.journals / f"{index:08}.jsonl"
                with judge.Judge(
                    path, max_calls=self.max_calls, provider=self.provider, pool=self, index=index
                ) as client:
                    result = evaluate_one(index, client)
                with self.condition:
                    records = [self.records[index, t] for t in range(client.tasks)]
                result["judge_assignments"] = [
                    {
                        key: r.get(key)
                        for key in (
                            "local_task",
                            "kind",
                            "provider",
                            "requested_model",
                            "model_version",
                            "upstream",
                            "error",
                        )
                    }
                    for r in records
                ]
                consulted = {r["provider"] for r in records if r["attempts"]}
                result["judge_group"] = "mixed" if len(consulted) > 1 else next(iter(consulted), "no_judge")
                checkpoint(self.folder, index, result, self.previous)
                self.results[index] = result
        except TransportInterrupted as exc:
            self.pause(str(exc))
        except BaseException:
            self.pause("local_failure")
            raise

    def _materialize(self):
        """Stable task IDs in checkpoints. Global numbering is assigned only after workers drain."""
        ordered = []
        starts = {}
        for (index, _), entry in sorted(self.records.items()):
            starts.setdefault(index, len(ordered))
            ordered.append({**entry, "task": len(ordered)})
        write_rows(self.folder / "raw.jsonl", ordered)
        require(self.calls == sum(len(r["attempts"]) for r in ordered), "Attempt journal incomplete")
        if self.stop:
            # Preserve checkpoints completed by a previous segment, even if a different worker
            # paused the current segment before they could be revisited.
            if self.previous:
                for prior in (self.previous / "partials").glob("*.json"):
                    index = int(prior.stem)
                    if self.results[index] is None:
                        checkpoint(self.folder, index, read(prior), self.previous)
            write(
                self.folder / "pause.json",
                {
                    "reason": self.stop,
                    "attempts": self.calls,
                    "max_calls": self.max_calls,
                    "rejected": [
                        [r["question_index"], r["local_task"]]
                        for r in ordered
                        if rejected(r.get("error") or "")
                    ],
                },
            )
            raise TransportInterrupted(self.stop)
        for index, result in enumerate(self.results):
            require(result is not None, "Missing question checkpoint")
            if "judge_tasks" in result:
                result["judge_tasks"] = [starts[index] + n for n in result["judge_tasks"]]
            elif result.get("judge_task") is not None:
                result["judge_task"] += starts[index]
        return {
            "judge_registration": self.registration,
            "judge_requested": models(self.provider)[0],
            "judge_provider": self.provider,
            "judge_route": profile(self.provider),
            "judge_calls": self.calls,
            "judge_providers": sorted({a["provider"] for r in ordered for a in r["attempts"]}),
            "judge_versions": sorted({r["model_version"] for r in ordered if not r["error"]}),
        }

    def run(self, evaluate_one):
        with self.signals():
            with ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="assessment") as executor:
                jobs = [executor.submit(self._worker, evaluate_one) for _ in range(self.workers)]
                for job in jobs:
                    job.result()
            summary = self._materialize()
        return self.results, summary
