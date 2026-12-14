"""Exercise the full score, controlled continuation and replay paths against a local double."""

from __future__ import annotations

import shutil
import threading
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from eval import core, judge, parallel, transport
from eval.tests import test_p5 as fixtures
from eval.tests.test_parallel import ParallelStudy

COUNT = 1024
WORKERS = 8


def exercise(folder):
    study = ParallelStudy(methodName="runTest")
    try:
        study.setUp()
        study.n = COUNT
        study.qs = [
            fixtures.item(f"q{i}", f"f{i // 16}", question=f"Triangle {i}", evidence=[study.e])
            for i in range(COUNT)
        ]
        study.questions.unlink()
        core.write_rows(study.questions, study.qs)
        lines = study.lock.read_text().splitlines()
        study.lock.write_text(
            "\n".join(
                f"{core.sha(study.questions)}  benchmark/dev.jsonl"
                if "benchmark/dev.jsonl" in line
                else line
                for line in lines
            )
            + "\n"
        )
        study.responses.unlink()
        core.write_rows(study.responses, [fixtures.answer(q["question_id"]) for q in study.qs])
        accepted = Counter()
        lock = threading.Lock()
        reject = True

        def synthetic(provider, body, key):
            nonlocal reject
            data = core.loads(body)
            qid = int(core.loads(data["messages"][1]["content"][0]["text"])["question"].split()[-1])
            kind = tuple(data["response_format"]["json_schema"]["schema"]["properties"])
            with lock:
                if reject and qid == COUNT // 2 and "criteria" in kind:
                    reject = False
                    raise judge.JudgeFailure("http_402")
                accepted[qid, kind] += 1
            return study.chat(provider, body, key)

        with (
            patch.object(
                judge, "request_openrouter", lambda body, key: synthetic("gemma-openrouter", body, key)
            ),
            patch.object(judge, "request_vllm", lambda body, key: synthetic("gemma-vllm", body, key)),
            patch.object(parallel, "verify_gemma_route"),
        ):
            with study.assertRaises(transport.TransportInterrupted):
                study.score(
                    WORKERS, max_calls=4 * COUNT + 1, provider="gemma-openrouter", fallback="gemma-vllm"
                )
            (first,) = study.interrupted()
            second = study.cli(
                "resume", "--run", first, "--live", "--workers", WORKERS // 2, "--provider", "gemma-vllm"
            )
            replay = study.cli("replay", "--run", second)
        study.assertFalse(reject)
        study.assertEqual(len(accepted), 4 * COUNT)
        study.assertEqual(set(accepted.values()), {1})
        summary = core.read(second / "summary.json")
        study.assertEqual(summary["judge_calls"], 4 * COUNT + 1)
        study.assertTrue(summary["complete_judgments"])
        study.assertEqual(core.sha(replay / "raw.jsonl"), core.sha(second / "raw.jsonl"))
        study.assertEqual(core.sha(replay / "scores.jsonl"), core.sha(second / "scores.jsonl"))
        for src, name in (
            (first / "pause.json", "pause.json"),
            (first / "raw.jsonl", "first.jsonl"),
            (second / "raw.jsonl", "synthetic_journal.jsonl"),
        ):
            shutil.copyfile(src, folder / name)
        result = {
            "synthetic": True,
            "questions": COUNT,
            "unique_completed_tasks": len(accepted),
            "attempts": summary["judge_calls"],
            "worker_counts": [WORKERS, WORKERS // 2],
            "replay_sha256": core.sha(replay / "raw.jsonl"),
            "route_counts": {
                k: v["questions"] for k, v in summary["route_sensitivity"]["by_group"].items()
            },
            "duplicate_acceptances": sum(n - 1 for n in accepted.values()),
        }
        core.write(folder / "summary.json", result)
        print(core.canonical(result))
    finally:
        study.doCleanups()


def main():
    inputs = [Path(__file__), Path(__file__).with_name("test_parallel.py"), Path(fixtures.__file__)]
    with core.run(
        "load-test",
        inputs,
        {
            "synthetic": True,
            "network": "blocked",
            "in_process_double": True,
            "questions": COUNT,
            "workers": WORKERS,
            "max_calls": COUNT * 4 + 1,
        },
    ) as folder:
        exercise(folder)


if __name__ == "__main__":
    main()
