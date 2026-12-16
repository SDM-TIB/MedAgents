"""Generic OpenAI-compatible Chat Completions client (text, images, and tools).

All model names and parameters come from step1/models.json. Credentials and endpoint
URL are supplied via environment variables (LLM_BASE_URL / LLM_API_KEY or OPENAI_API_KEY)
so any OpenAI-compatible provider can run the pipeline without provider-specific tooling.
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

DEFAULT_BASE_URL = "https://api.openai.com/v1"
MEDIA = {".webp": "image/webp", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
LOOPBACK = {"localhost", "127.0.0.1", "::1"}


class TransportError(RuntimeError):
    """Raised when an endpoint request fails."""

    def __init__(self, reason: str, fatal: bool = False):
        super().__init__(reason)
        self.fatal = fatal


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def load_step1_models(path: Path | None = None) -> dict:
    """Load the central Step 1 model configuration."""
    target = path or (Path(__file__).resolve().parents[1] / "step1" / "models.json")
    return json.loads(target.read_text(encoding="utf-8"))


def _post(request: urllib.request.Request, timeout: float):
    try:
        with _OPENER.open(request, timeout=timeout) as response:
            return response.status, response.read(), dict(response.headers)
    except urllib.error.HTTPError as exc:
        return exc.code, b"", dict(exc.headers or {})


class ChatClient:
    """Minimal, provider-agnostic OpenAI-compatible Chat Completions client."""

    def __init__(
        self,
        model: str,
        *,
        endpoint: str | None = None,
        key_env: str | None = None,
        effort: str | None = None,
        timeout: float = 300,
        retries: int = 2,
        plain_http: bool = False,
    ):
        base = (endpoint or os.environ.get("LLM_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        url = urlsplit(base)
        if url.scheme not in ("https", "http") or not url.hostname or url.query or url.fragment:
            raise ValueError("endpoint must be an http(s) base URL such as https://host/v1")
        if url.username or url.password:
            raise ValueError("put no credentials in the endpoint URL")
        if url.scheme == "http" and url.hostname not in LOOPBACK and not plain_http:
            raise ValueError("unencrypted endpoints need an explicit opt-in")
        if not model or not isinstance(model, str):
            raise ValueError("model name required")
        if not 0 <= retries <= 5 or timeout <= 0:
            raise ValueError("retries must be 0..5 and timeout positive")
        self.endpoint = base
        self.model = model
        self.effort = effort
        self.key_env = key_env
        self.timeout = timeout
        self.retries = retries

    def _api_key(self) -> str | None:
        if self.key_env is not None:
            key = os.environ.get(self.key_env)
            if not key:
                raise ValueError(f"environment variable {self.key_env} is not set")
            return key
        for candidate in ("LLM_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY"):
            val = os.environ.get(candidate)
            if val:
                return val
        return None

    def identity(self) -> dict:
        return {
            "transport": "chat.completions",
            "endpoint": self.endpoint,
            "id": self.model,
            "effort": self.effort,
        }

    def close(self) -> None:
        pass

    def _request(self, body: dict) -> dict:
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        api_key = self._api_key()
        if api_key:
            headers["Authorization"] = "Bearer " + api_key
        reason = "no attempt"
        for attempt in range(self.retries + 1):
            if attempt:
                time.sleep(min(60, 2**attempt))
            req = urllib.request.Request(
                self.endpoint + "/chat/completions", data=payload, headers=headers, method="POST"
            )
            try:
                status, raw, _ = _post(req, self.timeout)
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                reason = "connection " + type(exc).__name__
                continue
            if status in (401, 403, 404):
                raise TransportError(f"endpoint refused model or credential (HTTP {status})", fatal=True)
            if status == 429 or status >= 500:
                reason = f"HTTP {status}"
                continue
            if status != 200:
                raise TransportError(f"request rejected (HTTP {status})")
            return json.loads(raw)
        raise TransportError("endpoint unavailable: " + reason, fatal=reason == "HTTP 429")

    def complete(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        max_tokens: int | None = None,
        temperature: float = 0,
    ) -> dict:
        """Send a standard Chat Completions turn and return choice + usage metadata."""
        body: dict = {"model": self.model, "messages": messages, "temperature": temperature}
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if self.effort is not None:
            body["reasoning_effort"] = self.effort
        if tools:
            body["tools"] = tools
        observation = self._request(body)
        choice = observation["choices"][0]
        message = choice["message"]
        usage = observation.get("usage") or {}
        return {
            "message": message,
            "finish_reason": choice.get("finish_reason"),
            "model_reported": observation.get("model", self.model),
            "usage": {
                k: usage[k]
                for k in ("input_tokens", "output_tokens", "prompt_tokens", "completion_tokens", "total_tokens")
                if type(usage.get(k)) is int and usage[k] >= 0
            },
        }

    def send(self, prompt: str, images=()) -> tuple[str, dict]:
        """Send one user prompt with local images and return (content, metadata)."""
        parts = [{"type": "text", "text": prompt}]
        for path in map(Path, images):
            kind = MEDIA[path.suffix.lower()]
            data = base64.b64encode(path.read_bytes()).decode("ascii")
            parts.append({"type": "image_url", "image_url": {"url": f"data:{kind};base64,{data}"}})
        res = self.complete([{"role": "user", "content": parts}])
        content = res["message"].get("content", "")
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if p.get("type") == "text")
        if not isinstance(content, str) or not content.strip():
            raise TransportError("empty answer")
        metadata = dict(res["usage"])
        metadata["model_reported"] = res["model_reported"]
        return content, metadata
