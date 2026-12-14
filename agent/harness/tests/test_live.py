"""Live smoke tests: one synthetic question per native harness and stage.

They call real endpoints and are skipped unless CARDIOCITE_LIVE=1:

    CARDIOCITE_LIVE=1 build/harness-env/venv/bin/python -m pytest agent/harness/tests/test_live.py -m live

Only the fictional "Lumen syndrome" fixture is sent. Astra uses the existing
login of the installed codex binary; the hosted open models use OpenRouter;
LFM3-VL needs CARDIOCITE_LFM3_BASE_URL (there is no hosted endpoint). The
assertions check the plumbing (native images, tools, contract), not model quality.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from agent.harness import config
from agent.harness.tests.conftest import CANARY, all_text

pytestmark = [pytest.mark.live,
              pytest.mark.skipif(os.environ.get("CARDIOCITE_LIVE") != "1", reason="set CARDIOCITE_LIVE=1")]
MODELS = Path(__file__).with_name("models")


def available(model: str) -> str | None:
    if model == "astra":
        return None if shutil.which("codex") else "codex binary not installed"
    if model == "lfm3":
        return None if os.environ.get("CARDIOCITE_LFM3_BASE_URL") else "CARDIOCITE_LFM3_BASE_URL not set"
    return None if config.secret("OPENROUTER_API_KEY") else "OPENROUTER_API_KEY not available"


@pytest.fixture(scope="module")
def runs_dir():
    path = Path(tempfile.mkdtemp(prefix="harness-live-", dir=config.RUNS_DIR))
    yield path


def run_stage(runs_dir, fixture, stage, model, question, *extra):
    reason = available(Path(model).stem if model.endswith(".yaml") else model)
    if reason and not model.endswith(".yaml"):
        pytest.skip(reason)
    if model.endswith(".yaml") and not config.secret("OPENROUTER_API_KEY"):
        pytest.skip("OPENROUTER_API_KEY not available")
    module = {"s0": "s0_closed", "s1": "s1_text_rag", "s2": "s2_mm_rag", "s3": "s3_agent", "render": "render"}[stage]
    run_id = f"{stage}-{Path(model).stem}-{question}-{len(list(runs_dir.iterdir()))}"
    argv = [sys.executable, "-m", f"agent.stages.{module}", "--model", model, "--benchmark", str(fixture["benchmark"]),
            "--question-id", question, "--runs-dir", str(runs_dir), "--run-id", run_id, *extra]
    if stage != "s0":
        argv += ["--corpus", str(fixture["db"])]
    if stage in ("s1", "s2", "s3"):
        argv += ["--retrieval-cmd", fixture["retrieval_cmd"]]
    proc = subprocess.run(argv, cwd=config.REPO_ROOT, capture_output=True, text=True, timeout=1200)
    assert proc.returncode == 0, proc.stderr[-2000:]
    record = json.loads((runs_dir / run_id / "responses.jsonl").read_text().splitlines()[0])
    assert CANARY not in all_text(runs_dir / run_id)
    return record, runs_dir / run_id


STUDY = ["astra", "inkling2", "qwen4", "lfm3"]
VISION = STUDY + [str(MODELS / "pi-vision-probe.yaml")]


@pytest.mark.parametrize("model", VISION)
def test_s3_reads_image_only_facts_through_the_tools(runs_dir, fixture, model):
    record, _ = run_stage(runs_dir, fixture, "s3", model, "syn-image-1")
    assert record["status"] == "answered", record
    answer = " ".join(c["text"] for c in record["claims"])
    assert "47" in answer and "KESTREL" in answer.upper(), "both facts exist only in the page image"
    assert record["images_delivered"] >= 1 and record["pages_unseen"] == [] and record["foreign_tool_calls"] == 0
    assert record["searches_used"] <= record["search_limit"]


@pytest.mark.parametrize("model", VISION)
def test_s2_delivers_prompt_images_natively(runs_dir, fixture, model):
    record, _ = run_stage(runs_dir, fixture, "s2", model, "syn-image-1")
    assert record["status"] == "answered" and record["prompt_images"] == 3 and record["tool_calls"] == 1
    assert "47" in " ".join(c["text"] for c in record["claims"])


@pytest.mark.parametrize("model", STUDY)
def test_s0_and_s1_complete_without_images(runs_dir, fixture, model):
    for stage in ("s0", "s1"):
        record, _ = run_stage(runs_dir, fixture, stage, model, "syn-image-1")
        assert record["status"] in ("answered", "insufficient") and record["prompt_images"] == 0


@pytest.mark.parametrize("model", STUDY + [str(MODELS / "pi-lfm3-text.yaml")])
def test_images_off_counter_check(runs_dir, fixture, model):
    record, _ = run_stage(runs_dir, fixture, "s3", model, "syn-text-1", "--images", "off")
    assert record["status"] in ("answered", "insufficient") and record["images_delivered"] == 0
    assert record["images"] is False


@pytest.mark.parametrize("model", ["astra", "inkling2", "qwen4", str(MODELS / "pi-vision-probe.yaml")])
def test_oracle_skill_is_loaded_natively_and_render_is_paired(runs_dir, fixture, model):
    source, source_dir = run_stage(runs_dir, fixture, "s3", model, "syn-text-1")
    if source["status"] == "error":
        pytest.skip(f"source run failed: {source['error_type']}")
    renders = {mode: run_stage(runs_dir, fixture, "render", model, "syn-text-1", "--skills", mode,
                               "--source", str(source_dir / "responses.jsonl"))[0] for mode in ("off", "oracle")}
    assert renders["off"]["skills_loaded"] == [] and renders["off"]["skill_arm"] == "without"
    assert renders["oracle"]["skill"] == "writing-for-experts"
    for key in ("evidence_sha256", "claims_sha256", "packet_sha256"):
        assert renders["off"][key] == renders["oracle"][key]
    for record in renders.values():
        if record["status"] == "error":
            # A model that changes the decision or the claim structure is rejected, never repaired.
            assert record["error_type"] == "format" and record["claims"] == []
            continue
        assert record["status"] == source["status"]
        assert [c["pages"] for c in record["claims"]] == [c["pages"] for c in source["claims"]]
