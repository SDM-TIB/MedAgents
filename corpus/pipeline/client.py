"""Generic multimodal Chat Completions transport for page, caption and graphic label reading.

This file is transport only. It adds no instruction, system message or sampling choice:
each turn sends the caller's prompt text unchanged as one user message, followed by the
caller's images in order. The prompts themselves live in merge.txt, schema-example.txt,
caption.txt and figure_ocr.txt.

Study setting, for the methods section: the CardioCite corpus was produced with the model
"gpt-6.3-astra" at reasoning effort "low". Both values describe the study. Users choose their own model and effort. Any endpoint that implements POST {endpoint}/chat/completions with
image_url content parts can be used; results obtained with another model or endpoint are
a new edition and are recorded as such.

Credentials are read from an environment variable at request time. They are never written
to a request record, an error message or a log.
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

STUDY_MODEL = "gpt-6.3-astra"
STUDY_EFFORT = "low"
MEDIA = {".webp": "image/webp", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
LOOPBACK = {"localhost", "127.0.0.1", "::1"}


class TransportError(RuntimeError):
    """A request that produced no usable answer. fatal means that further requests are pointless."""

    def __init__(self, reason, fatal=False):
        super().__init__(reason)
        self.fatal = fatal


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    # A redirect would forward the page content and the Authorization header to another host.
    def redirect_request(self, *args, **kwargs):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def _post(request, timeout):
    """Return (status, body). The single place that touches the network."""
    try:
        with _OPENER.open(request, timeout=timeout) as response:
            return response.status, response.read(), dict(response.headers)
    except urllib.error.HTTPError as exc:
        return exc.code, b"", dict(exc.headers or {})


class ChatClient:
    def __init__(
        self,
        endpoint: str,
        model: str,
        *,
        key_env: str | None = "OPENAI_API_KEY",
        effort: str | None = None,
        timeout: float = 300,
        retries: int = 2,
        plain_http: bool = False,
    ):
        url = urlsplit(endpoint)
        if url.scheme not in ("https", "http") or not url.hostname or url.query or url.fragment:
            raise ValueError("endpoint must be an http(s) base URL such as https://host/v1")
        if url.username or url.password:
            raise ValueError("put no credentials in the endpoint URL")
        if url.scheme == "http" and url.hostname not in LOOPBACK and not plain_http:
            raise ValueError("unencrypted endpoints need an explicit opt-in")
        if not model or not isinstance(model, str):
            raise ValueError("model name required")
        if key_env is not None and not os.environ.get(key_env):
            raise ValueError(f"environment variable {key_env} is not set")
        if not 0 <= retries <= 5 or timeout <= 0:
            raise ValueError("retries must be 0..5 and timeout positive")
        self.endpoint = endpoint.rstrip("/")
        self.model, self.effort, self.key_env = model, effort, key_env
        self.timeout, self.retries = timeout, retries

    def identity(self):
        """Public model settings for run identity. Authentication remains external."""
        return {
            "transport": "chat.completions",
            "endpoint": self.endpoint,
            "id": self.model,
            "effort": self.effort,
            "revision": "as served by the endpoint, weight revision not reported",
        }

    def body(self, prompt: str, images):
        parts = [{"type": "text", "text": prompt}]
        for path in map(Path, images):
            kind = MEDIA[path.suffix.lower()]
            data = base64.b64encode(path.read_bytes()).decode("ascii")
            parts.append({"type": "image_url", "image_url": {"url": f"data:{kind};base64,{data}"}})
        body = {"model": self.model, "messages": [{"role": "user", "content": parts}]}
        if self.effort is not None:
            body["reasoning_effort"] = self.effort
        return body

    def send(self, prompt: str, images) -> tuple[str, dict]:
        payload = json.dumps(self.body(prompt, images), ensure_ascii=False).encode()
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.key_env is not None:
            headers["Authorization"] = "Bearer " + os.environ[self.key_env]
        reason = "no attempt"
        for attempt in range(self.retries + 1):
            if attempt:
                time.sleep(min(60, 2**attempt))
            request = urllib.request.Request(
                self.endpoint + "/chat/completions", data=payload, headers=headers, method="POST"
            )
            try:
                status, raw, _ = _post(request, self.timeout)
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                reason = "connection " + type(exc).__name__
                continue
            if status in (401, 403, 404):
                raise TransportError(
                    f"endpoint refused the model or credential (HTTP {status})", fatal=True
                )
            if status == 429 or status >= 500:
                reason = f"HTTP {status}"
                continue
            if status != 200:
                raise TransportError(f"request rejected (HTTP {status})")
            try:
                observation = json.loads(raw)
                message = observation["choices"][0]["message"]
                content = message["content"]
                if isinstance(content, list):
                    content = "".join(p.get("text", "") for p in content if p.get("type") == "text")
                usage = observation.get("usage") or {}
            except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                raise TransportError("response is not a chat completion") from None
            if not isinstance(content, str) or not content.strip() or not isinstance(usage, dict):
                raise TransportError("empty answer")
            # Provider-specific usage objects can contain unrelated metadata.
            # Only retain scientific measurements and reported model identity.
            metadata = {
                k: usage[k]
                for k in (
                    "input_tokens",
                    "output_tokens",
                    "prompt_tokens",
                    "completion_tokens",
                    "total_tokens",
                )
                if type(usage.get(k)) is int and usage[k] >= 0
            }
            if isinstance(observation.get("model"), str):
                metadata["model_reported"] = observation["model"]
            return content, metadata
        raise TransportError("endpoint unavailable: " + reason, fatal=reason == "HTTP 429")
