"""Bind a native Qwen-Agent run to a live, probed loopback worker only."""

from __future__ import annotations

import os
import re
from urllib.parse import urlsplit

from eval.core import ROOT, read, require
from infra.refine.qwen import worker

LOCATOR = "CARDIOCITE_QWEN_SESSION"


def attach(model):
    name = os.environ.get(LOCATOR, "")
    require(
        re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-refine-qwen-[a-f0-9]{10}", name), "Active Qwen session required"
    )
    require(
        not any(k in os.environ for k in ("CARDIOCITE_PROVIDER_PORT", "CARDIOCITE_PROVIDER_TOKEN")),
        "Unexpected relay",
    )
    folder = ROOT / "runs" / name
    require(
        not folder.is_symlink()
        and not any((folder / f).exists() for f in ("manifest.json", "stopped.json", "released.json")),
        "Session is not active",
    )
    files = [folder / f for f in ("ready.json", "probe.json", "start.json")]
    ready, probe, meta = map(read, files)
    url = urlsplit(ready["url"])
    require(url.port and ready["url"] == f"http://127.0.0.1:{url.port}/v1", "Expected a private tunnel")
    require(
        meta["run_id"] == name
        and ready["server"]["snapshot"] == meta["models"]["qwen"] == worker.snapshot(),
        "Snapshot mismatch",
    )
    require(
        ready["model"]["id"] == probe["model"] == worker.MODEL
        and ready["model"]["max_model_len"] == worker.CONTEXT
        and probe.get("color") == "red"
        and probe.get("tool") == "record_color",
        "Missing verification",
    )
    require(
        model["name"] == "qwen4" and model["harness"] == "qwen_agent" and model["vision"],
        "Unexpected model",
    )
    model.update(
        model_id=worker.MODEL,
        endpoint={"provider": "private_vllm", "base_url": ready["url"]},
        revision={"kind": "open_weights", "huggingface": worker.MODEL, "commit": worker.REVISION},
    )
    model["qwen_agent"]["generate_cfg"]["max_input_tokens"] = worker.INPUT_TOKENS
    return files
