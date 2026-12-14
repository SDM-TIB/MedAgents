"""Fictional launch records only. No account, model or benchmark needed."""

import hashlib
from collections import Counter

import pytest

from eval.core import sha, write_rows
from infra import launch_audit as audit

SETTINGS = {
    "name": "astra",
    "harness": "codex_cli",
    "model_id": "gpt-6.3-astra",
    "reasoning_effort": "high",
    "codex_binary": "/usr/bin/codex",
    "auth": {"kind": "codex_login"},
}
ARGS = [
    "/usr/bin/codex",
    "exec",
    "--json",
    "--ignore-user-config",
    "--ephemeral",
    "--cd",
    "/fiction/work/one/workspace",
    "--color",
    "never",
    "--model",
    "gpt-6.3-astra",
    "--sandbox",
    "read-only",
    "-c",
    'web_search="disabled"',
    "-c",
    'model_reasoning_effort="high"',
]
HEADER = {"run_id": "fiction", "question_id": "synthetic"}
ROW = {
    **HEADER,
    "status": "insufficient",
    "trace": "traces/one.jsonl",
    "model": "astra",
    "stage": "s2",
    "prompt_images": 1,
    "foreign_tool_calls": 0,
    "claims": [],
}
BUDGET = {"search": {"calls": 12}, "wall_clock_s": 900}
META = {
    "run_id": "fiction",
    "stage": "s2",
    "model": SETTINGS,
    "budget": BUDGET,
    "seed": 9,
    "skills_mode": "off",
    "images": True,
    "benchmark": {"questions": 1},
}


def native():
    text = "fiction"
    digest = hashlib.sha256(text.encode()).hexdigest()
    prefix = {**HEADER, "source": "loop"}
    return [
        {
            **prefix,
            "type": "run_start",
            "stage": "s2",
            "images": True,
            "model": "astra",
            "model_id": "gpt-6.3-astra",
            "harness": "codex_cli",
            "budget": {"search": {"calls": 1}, "wall_clock_s": 900},
            "skills_mode": "off",
            "seed": 9,
            "prompt_sha256": digest,
        },
        {**prefix, "type": "prompt", "text": text, "text_sha256": digest, "images": [{}]},
        {**prefix, "type": "harness_start", "wall_clock_s": 900, "argv": [*ARGS, "--image", "a.png", "-"]},
        {**prefix, "type": "harness_end", "exit_code": 0},
        {**prefix, "type": "final", "status": "insufficient", "claims": []},
        {**prefix, "type": "run_end", "status": "insufficient"},
    ]


@pytest.mark.parametrize(
    "extra",
    [
        ["--model", "other"],
        ["-c", 'model="other"'],
        ["-c", 'profile="other"'],
        ["-c", 'sandbox_mode="other"'],
        ["-c", "tools.web_search=true"],
        ["-c", "features.apps=true"],
        ["--cd", "/other"],
        ["--color", "auto"],
        ["-c", 'model_reasoning_effort="medium"'],
        ["--sandbox", "other"],
        ["--model=other"],
        ["-c", 'web_search="live"'],
        ["-c", '"model_reasoning_effort"="low"'],
        ["--image", "second.png"],
        ["--cd"],
    ],
)
def test_hidden_overrides_and_extra_images_are_rejected(extra):
    with pytest.raises(ValueError):
        audit.frontier(SETTINGS, {"argv": [*ARGS, *extra, "-"]}, 0)


@pytest.mark.parametrize(
    "i,key,value",
    [
        (0, "budget", BUDGET),
        (0, "model_id", "other"),
        (1, "text", "changed"),
        (2, "wall_clock_s", 1500),
        (3, "run_id", "other"),
        (4, "claims", [{}]),
        (5, "status", "error"),
    ],
)
def test_trace_mismatch(i, key, value):
    events = native()
    events[i][key] = value
    with pytest.raises(ValueError):
        audit.inspect(events, ROW, META, Counter())


def test_launch_is_counted_exactly_once_and_foreign_calls_remain_visible():
    events = native()
    events.append(
        {
            **HEADER,
            "type": "native_tool_call",
            "source": "adapter",
            "name": "list_mcp_resources",
            "foreign": True,
        }
    )
    counts = Counter()
    row = {**ROW, "foreign_tool_calls": 1}
    audit.inspect(events, row, META, counts)
    assert counts["launches"] == counts["checked_cli_high"] == 1
    assert counts["resource_listings"] == counts["questions_with_foreign_calls"] == 1
    with pytest.raises(ValueError, match="outside tool"):
        audit.inspect(events, ROW, META, Counter())
    with pytest.raises(ValueError, match="duplicate native"):
        audit.inspect(events + events[2:4], row, META, Counter())


def test_blocked_and_carried_are_not_native_invocations():
    events = native()
    row = {**ROW, "stage": "render", "carried_abstention": True}
    meta = {**META, "stage": "render"}
    events[0].update(stage="render", budget=BUDGET)
    counts = Counter()
    audit.inspect(events[:2] + events[4:], row, meta, counts)
    with pytest.raises(ValueError):
        audit.inspect(events, row, meta, counts)
    for event in events[-2:]:
        event["status"] = "error"
    events[-2]["error_type"] = "source_not_completed"
    row.update(status="error", error_type="source_not_completed", carried_abstention=False)
    assert audit.inspect(events[-2:], row, meta, counts) is None
    assert counts["carried"] == counts["blocked"] == 1
    assert not counts["launches"] and not counts["checked_cli_high"]


def test_manifest_covers_all_and_only_the_assigned_traces(tmp_path):
    (tmp_path / "traces").mkdir()
    trace = tmp_path / ROW["trace"]
    write_rows(trace, native())
    write_rows(tmp_path / "responses.jsonl", [ROW])
    outputs = {ROW["trace"]: sha(trace)}
    meta = {**META, "outputs_sha256": outputs}
    assignments, report = audit.collect(tmp_path, meta)
    assert len(assignments) == report["n"] == report["insufficient"] == report["checked_cli_high"] == 1
    outputs["traces/other.jsonl"] = sha(trace)
    with pytest.raises(ValueError, match="Unmatched"):
        audit.collect(tmp_path, meta)
    trace.write_text("changed")
    with pytest.raises(ValueError, match="changed input"):
        audit.collect(tmp_path, meta)
