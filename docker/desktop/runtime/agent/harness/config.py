"""Paths, budget and model configuration of the agent harness."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
AGENT_DIR = REPO_ROOT / "agent"
HARNESS_DIR = AGENT_DIR / "harness"
MODELS_DIR = AGENT_DIR / "models"
SKILLS_DIR = AGENT_DIR / ".agents" / "skills"
BUDGET_FILE = HARNESS_DIR / "budget.yaml"
ENV_DIR = Path(os.environ.get("CARDIOCITE_HARNESS_ENV", REPO_ROOT / "build" / "harness-env")).resolve()
NODE_MODULES = ENV_DIR / "node" / "node_modules"
SANDBOX_PYTHON_ENV = ENV_DIR / "sandbox-venv"
DEFAULT_CORPUS = REPO_ROOT / "build" / "corpus" / "corpus.sqlite"
DEFAULT_RETRIEVAL_CMD = "python -m retrieval search --query {query} --k {k}"
RUNS_DIR = REPO_ROOT / "runs"
# Local credential file outside the repository; read on demand, never copied or logged.
DOTENV_FILES = (REPO_ROOT.parent / ".env",)

HARNESSES = ("codex_cli", "codex_sdk", "qwen_agent", "pi")
STAGES = ("s0", "s1", "s2", "s3", "render")


class ConfigError(RuntimeError):
    pass


def load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a mapping")
    return data


def load_budget(path: str | Path | None = None) -> dict:
    budget = load_yaml(path or BUDGET_FILE)
    for section, keys in {"search": ("calls", "top_k", "timeout_s"), "rag": ("text_pages", "image_pages"),
                          "read_page": ("max_neighbors",), "images": ("max_side_px", "format"),
                          "bash": ("default_timeout_s", "max_timeout_s", "max_output_chars",
                                   "max_attached_images", "max_file_bytes")}.items():
        for key in keys:
            if key not in budget.get(section, {}):
                raise ConfigError(f"budget lacks {section}.{key}")
    for key in ("wall_clock_s", "kill_grace_s"):
        if key not in budget:
            raise ConfigError(f"budget lacks {key}")
    return budget


def load_model(name_or_path: str) -> dict:
    path = Path(name_or_path)
    if not path.suffix:
        path = MODELS_DIR / f"{name_or_path}.yaml"
    if not path.is_file():
        raise ConfigError(f"model configuration not found: {path}")
    model = load_yaml(path)
    if name_or_path == "compatible" and os.getenv("CC_MODEL"):
        model["model_id"] = os.environ["CC_MODEL"]
    for key in ("name", "model_family", "harness", "model_id"):
        if not model.get(key):
            raise ConfigError(f"{path} lacks '{key}'")
    if model["harness"] not in HARNESSES:
        raise ConfigError(f"{path}: unknown harness {model['harness']!r}")
    model["_file"] = str(path)
    model["_sha256"] = file_sha256(path)
    return model


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_sha256(value) -> str:
    """SHA-256 of the canonical JSON form (sorted keys, compact, UTF-8)."""
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def secret(name: str) -> str | None:
    """Value of a credential from the process environment or the local .env file."""
    value = os.environ.get(name)
    if value:
        return value
    pattern = re.compile(rf"^\s*(?:export\s+)?{re.escape(name)}\s*=\s*(.*)$")
    for file in DOTENV_FILES:
        try:
            lines = file.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            match = pattern.match(line)
            if match:
                return match.group(1).strip().strip("'\"") or None
    return None


def endpoint(model: dict, state_dir: Path | None = None) -> dict:
    """Resolve the model endpoint. ``base_url_env`` lets a deployment override the URL."""
    ep = dict(model.get("endpoint") or {})
    port = os.environ.get("CARDIOCITE_PROVIDER_PORT")
    if port and model["name"] in ("qwen4", "inkling2") and state_dir is not None:
        if not (port.isdecimal() and 1 <= int(port) <= 65535 and os.getenv("CARDIOCITE_PROVIDER_TOKEN")):
            raise ConfigError("Missing or invalid private route")
        if any(os.getenv(ep.get(k, "")) for k in ("base_url_env", "model_id_env")):
            raise ConfigError("Conflicting serving options")
        qid = state_dir.parent.name
        run_id = state_dir.parents[2].name
        if not all(re.fullmatch(r"[a-zA-Z0-9._-]{1,160}", x) and x not in (".", "..") for x in (run_id, qid)):
            raise ConfigError("Invalid relay identifier")
        ep["base_url"] = f"http://127.0.0.1:{port}/audited/{run_id}/{qid}/v1"
        ep["api_key_env"] = "CARDIOCITE_PROVIDER_TOKEN"
        return ep
    if ep.get("base_url_env") and os.environ.get(ep["base_url_env"]):
        ep["base_url"] = os.environ[ep["base_url_env"]]
    if ep.get("model_id_env") and os.environ.get(ep["model_id_env"]):
        ep["model_id"] = os.environ[ep["model_id_env"]]
    return ep


def base_env() -> dict:
    """Minimal environment for harness processes. Credentials are added explicitly per adapter."""
    env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG", "LC_ALL", "USER", "LOGNAME", "TMPDIR",
                                       "XDG_RUNTIME_DIR", "SSL_CERT_FILE", "SSL_CERT_DIR") if k in os.environ}
    env.setdefault("LANG", "C.UTF-8")
    return env


def git_commit() -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True,
                                  timeout=20).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            return ""
    status = run("status", "--porcelain", "--", "agent", "protocols")
    return {"commit": run("rev-parse", "HEAD") or None, "dirty_agent_or_protocols": bool(status)}


def safe_id(value: str) -> str:
    """File-system safe form of an identifier; unique because a hash is appended when it changed."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", value)[:80]
    if cleaned != value:
        cleaned += "-" + hashlib.sha256(value.encode("utf-8")).hexdigest()[:10]
    return cleaned
