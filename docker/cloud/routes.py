"""One independent tool session per provider. Never retry a clinical abstention."""
import os
import time
from threading import Lock
from pathlib import Path

ROUTER = "https://openrouter.ai/api/v1"
KEY = Path("/run/router/api-key")


# Only cache an explicit access denial, scoped to this process and API operation.
_disabled = {}
_lock = Lock()


def unavailable(operation, model):
    with _lock:
        return time.monotonic() < _disabled.get((operation, model), 0)


def deny(operation, model, code):
    if str(code) in ("403", "404"):
        with _lock:
            _disabled[operation, model] = time.monotonic() + 300


def models(operation):
    for model in dict.fromkeys((os.environ["CC_MODEL"], os.getenv("CC_SECONDARY", "gemini-2.5-flash"))):
        if model and not unavailable(operation, model):
            yield dict(name="gemini", model_family="google", model_id=model,
                       harness="vertex", vision=True)
    if KEY.is_file():
        yield dict(name="router", model_family="chat-completions",
                   model_id=os.getenv("CC_ROUTER_MODEL", "qwen/qwen4-35b-a3b"),
                   harness="qwen_agent", vision=True,
                   endpoint=dict(base_url=ROUTER, api_key_env="OPENROUTER_API_KEY"),
                   qwen_agent=dict(use_raw_api=True, generate_cfg={}))


def generate(attempt, question, progress, history, video):
    for model in models("stream"):
        if model["harness"] == "qwen_agent":
            os.environ["OPENROUTER_API_KEY"] = KEY.read_text().strip()
        result = attempt(question, progress, history, video, model)
        print("Answer route", model["model_id"], result.get("status"), result.get("reason",""),flush=True)
        if result.get("status") != "error" or result.get("reason") != "provider":
            return result
        progress("formatting")
    return dict(status="error", reason="provider")
