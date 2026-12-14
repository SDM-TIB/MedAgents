"""Constrained multimodal transports. Every submission selects one explicit route."""

from __future__ import annotations

import http.client
import os
import re
import urllib.error
import urllib.request

from .core import CONFIG, PACKAGE, ROOT, canonical, loads, read, require, sha, string

GEMMA = read(PACKAGE / "gemma.json")
GEMINI_ROUTES = ("google", "openrouter")
GEMMA_ROUTES = ("gemma-openrouter", "gemma-vllm")
PROVIDERS = GEMINI_ROUTES + GEMMA_ROUTES


class JudgeFailure(Exception):
    """The assessment is missing. This is separate from a negative judgment."""


class TransportInterrupted(RuntimeError):
    """Only explicit rejection or a controlled pause can permit a continuation."""


def check(ok, reason="invalid_judgment"):
    if not ok:
        raise JudgeFailure(reason)


def credentials(provider):
    if provider == "gemma-vllm":
        value = os.getenv("CARDIOCITE_JUDGE_API_KEY")
        require(
            string(value) and value.isascii() and all(32 < ord(c) < 127 for c in value),
            "A temporary local judge token is required",
        )
        local_url()
        return value
    name = {
        "google": "GEMINI_API_KEY",
        "openrouter": "OPENROUTER_API_KEY",
        "gemma-openrouter": "OPENROUTER_API_KEY",
    }[provider]
    value = os.getenv(name)
    path = ROOT.parent / ".env"
    if not value and path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            field, _, raw = line.partition("=")
            if field.strip() == name:
                value = raw.strip().strip("'\"")
                break
    require(string(value), f"{name} is unavailable")
    return value


def models(provider):
    require(provider in PROVIDERS, "Invalid judge transport")
    if provider in GEMMA_ROUTES:
        require(
            GEMMA["hf_repo"] == "google/gemma-4-26B-A4B-it"
            and GEMMA["hf_sha"] == "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
            and GEMMA["relay_slug"] == "google/gemma-4-26b-a4b-it-20260403"
            and CONFIG["gemma_endpoint"] == "coreweave/bf16"
            and CONFIG["gemma_upstream"] == "CoreWeave"
            and GEMMA["served_model_name"] == "gemma-4-26b-a4b-it-" + GEMMA["hf_sha"]
            and GEMMA["relay_model"] == "google/gemma-4-26b-a4b-it",
            "Invalid Gemma revision",
        )
        model = GEMMA["served_model_name" if provider == "gemma-vllm" else "relay_model"]
        return model, model
    expected = CONFIG["expected_model_version"]
    require(expected == "gemini-3.6-flash" and CONFIG["family"] == "gemini", "Invalid judge revision")
    if provider == "openrouter":
        requested = CONFIG["openrouter_model"]
        require(requested == f"google/{expected}", "Relay must request the same Google revision")
        return requested, requested
    requested = CONFIG["requested_model"]
    require(requested == expected, "The direct judge must request its exact registered revision")
    return requested, expected


def profile(provider):
    requested, expected = models(provider)
    result = {"provider": provider, "requested_model": requested, "expected_revision": expected}
    if provider in GEMINI_ROUTES:
        return {**result, "family": "gemini", "revision": CONFIG["expected_model_version"]}
    result.update(
        family="gemma",
        hf_sha=GEMMA["hf_sha"],
        hf_repo=GEMMA["hf_repo"],
        checkpoint_registry_sha256=GEMMA["checkpoint_registry_sha256"],
    )
    if provider == "gemma-openrouter":
        result.update(
            revision=GEMMA["relay_slug"],
            endpoint=CONFIG["gemma_endpoint"],
            weight_identity="unattested_hosted_revision",
        )
    else:
        result.update(revision=GEMMA["hf_sha"], weight_identity="revision_named_server")
    return result


def same_judge(first, second):
    left, right = profile(first), profile(second)
    return (left["family"], left["revision"]) == (right["family"], right["revision"])


def registration(provider, fallback=None):
    """Only registered, one-way changes can follow a recorded rejection."""
    models(provider)
    if fallback is not None:
        models(fallback)
        require(
            provider != fallback
            and (same_judge(provider, fallback) or (provider, fallback) == GEMMA_ROUTES),
            "Incompatible fallback provider",
        )
    return {"judge_provider": provider, "judge_fallback": fallback, "judge_switch": None}


def routes(params):
    source, target = params["judge_provider"], params["judge_fallback"]
    registration(source, target)
    switch = params["judge_switch"]
    if switch is None:
        require(params["provider"] == source, "Unregistered judge change")
        return {source}
    require(
        target
        and params["provider"] == target
        and switch["from"] == source
        and switch["to"] == target
        and rejected(switch["reason"]),
        "Unregistered judge change",
    )
    return {source, target}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def verify_gemma_route(provider):
    """Check public target metadata or the launcher's local checksum registry before admission."""
    if provider == "gemma-vllm":
        path = ROOT / "infra/gemma/checkpoint.json"
        require(sha(path) == GEMMA["checkpoint_registry_sha256"], "Changed local checkpoint registry")
        spec = read(path)
        require(
            spec["repo_id"] == GEMMA["hf_repo"]
            and spec["revision"] == GEMMA["hf_sha"]
            and spec["files"]
            == {k: {"bytes": v["bytes"], "sha256": v["sha256"]} for k, v in GEMMA["files"].items()},
            "Inconsistent local checkpoint registry",
        )
    elif provider == "gemma-openrouter":
        try:
            with urllib.request.build_opener(NoRedirect()).open(
                "https://openrouter.ai/api/v1/models", timeout=30
            ) as response:
                data = loads(response.read())["data"]
            matches = [m for m in data if m["id"] == GEMMA["relay_model"]]
            valid = (
                len(matches) == 1
                and matches[0]["canonical_slug"] == GEMMA["relay_slug"]
                and matches[0]["hugging_face_id"] == GEMMA["hf_repo"]
            )
        except (OSError, ValueError, TypeError, KeyError, http.client.HTTPException):
            raise ValueError("Gemma catalogue preflight unavailable") from None
        require(valid, "Changed Gemma catalogue revision")


def _post(url, payload, headers, *, private=False):
    request = urllib.request.Request(
        url, data=payload, method="POST", headers={"Content-Type": "application/json", **headers}
    )
    handlers = [NoRedirect()]
    if private:
        handlers.append(urllib.request.ProxyHandler({}))
    try:
        with urllib.request.build_opener(*handlers).open(request, timeout=CONFIG["timeout_seconds"]) as r:
            return loads(r.read())
    except urllib.error.HTTPError as error:
        # Never retain headers, provider error bodies or untrusted message text.
        error.close()
        raise JudgeFailure(f"http_{error.code}") from None
    except (OSError, ValueError, http.client.HTTPException):
        raise JudgeFailure("network_or_json_error") from None


def request_google(payload, key):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{models('google')[0]}:generateContent"
    return _post(url, payload, {"x-goog-api-key": key})


def chat_body(original, provider):
    """Translate only the wire envelope. Text, part order, image bytes and schema are unchanged."""
    request = loads(original)
    system = request["systemInstruction"]["parts"][0]["text"]
    parts = []
    for part in request["contents"][0]["parts"]:
        if "text" in part:
            parts.append({"type": "text", "text": part["text"]})
        else:
            image = part["inlineData"]
            url = "data:" + image["mimeType"] + ";base64," + image["data"]
            parts.append({"type": "image_url", "image_url": {"url": url}})
    generation = request["generationConfig"]
    body = {
        "model": models(provider)[0],
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": parts}],
        "max_tokens": generation["maxOutputTokens"],
        "seed": generation["seed"],
        "temperature": generation["temperature"],
        "stream": False,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "assessment",
                "strict": True,
                "schema": generation["responseJsonSchema"],
            },
        },
    }
    if provider == "gemma-vllm":
        body.update(chat_template_kwargs={"enable_thinking": False}, include_reasoning=False)
    else:
        body["provider"] = {"data_collection": "deny", "allow_fallbacks": False, "require_parameters": True}
        if provider == "gemma-openrouter":
            body["provider"]["only"] = [CONFIG["gemma_endpoint"]]
            body["reasoning"] = {"enabled": False, "exclude": True}
    return canonical(body).encode("utf-8")


def openrouter_body(original):
    return chat_body(original, "openrouter")


def wire_body(original, provider):
    return original if provider == "google" else chat_body(original, provider)


def chat_response(raw, *, local=False):
    check(isinstance(raw, dict), "invalid_response")
    normalized = {
        "modelVersion": raw.get("model"),
        "provider": "private-vllm" if local else raw.get("provider"),
        "candidates": [],
    }
    choices = raw.get("choices")
    if not choices and isinstance(raw.get("error"), dict):
        code = raw["error"].get("code")
        if type(code) is int and rejected(f"http_{code}"):
            raise JudgeFailure(f"http_{code}")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        return normalized
    choice = choices[0]
    finish = choice.get("finish_reason")
    normalized["finish_status"] = (
        finish if finish in ("length", "stop", "content_filter", "error", "tool_calls") else "unknown"
    )
    message = choice.get("message")
    if not isinstance(message, dict):
        return normalized
    # Deliberately discard all other upstream fields, including reasoning and usage.
    normalized["candidates"] = [
        {
            "finishReason": "STOP" if choice.get("finish_reason") == "stop" else "OTHER",
            "content": {"parts": [{"text": message.get("content")}]},
        }
    ]
    return normalized


def request_openrouter(payload, key):
    return chat_response(
        _post("https://openrouter.ai/api/v1/chat/completions", payload, {"Authorization": "Bearer " + key})
    )


def local_url():
    port = os.getenv("CARDIOCITE_JUDGE_PORT", "8000")
    require(re.fullmatch(r"[1-9][0-9]{0,4}", port) and int(port) < 65536, "Invalid loopback port")
    return f"http://127.0.0.1:{port}/v1/chat/completions"


def request_vllm(payload, key):
    return chat_response(
        _post(local_url(), payload, {"Authorization": "Bearer " + key}, private=True), local=True
    )


def validate_upstream(provider, upstream):
    if provider == "openrouter":
        check(upstream in ("Google", "Google AI Studio"), "wrong_upstream")
    elif provider == "gemma-openrouter":
        check(upstream == CONFIG["gemma_upstream"], "wrong_upstream")
    elif provider == "gemma-vllm":
        check(upstream == "private-vllm", "wrong_upstream")


def transient(code):
    return bool(re.fullmatch("http_(429|5[0-9][0-9])", code))


def rejected(code):
    return code == "http_402" or transient(code)
