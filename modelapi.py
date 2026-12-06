"""Client for Modal Model APIs (OpenAI-compatible chat completions over SSE).

Requests are always streamed: shared endpoints buffer reasoning models for a long time on
non-streamed calls, while SSE returns tokens immediately. Responses are reassembled into the
standard chat.completion shape, plus "reasoning_content" extracted from the deltas.
"""

import json
import os
import random
import time

import requests


def _headers(endpoint, affinity_key):
    """Proxy endpoints authenticate with the Modal proxy token; self-hosted vLLM endpoints
    (auth="bearer") with their own API key. The affinity header is a Model API feature only."""
    if endpoint.get("auth") == "bearer":
        return {"Authorization": f"Bearer {os.environ[endpoint['key_env']]}"}
    h = {"Authorization": f"Bearer {os.environ['MODAL_PROXY_TOKEN_ID']}."
                         f"{os.environ['MODAL_PROXY_TOKEN_SECRET']}"}
    if affinity_key:
        h["Modal-Routing-Affinity-Key"] = affinity_key
    return h


def chat(endpoint, messages, *, max_tokens=4096, temperature=None, top_p=None,
         reasoning_effort=None, affinity_key=None, timeout=600, retries=8):
    """One chat completion against an OpenAI-compatible endpoint, reassembled from SSE."""
    url = endpoint["url"].rstrip("/") + "/v1/chat/completions"
    body = {"model": endpoint["model"], "messages": messages,
            "max_tokens": max_tokens, "stream": True}
    if temperature is not None:
        body["temperature"] = temperature
    if top_p is not None:
        body["top_p"] = top_p
    if reasoning_effort is not None and endpoint.get("effort", True):
        body["reasoning_effort"] = reasoning_effort
    headers = _headers(endpoint, affinity_key)

    delay = 1.0
    for attempt in range(retries):
        try:
            with requests.post(url, json=body, headers=headers, timeout=timeout, stream=True) as r:
                if r.status_code == 429 or r.status_code >= 500 or r.status_code == 503:
                    raise _Retryable(float(r.headers.get("Retry-After") or delay))
                r.raise_for_status()
                return _reassemble(r)
        except (requests.RequestException, _Retryable) as e:
            if attempt == retries - 1:
                raise
            wait = e.wait if isinstance(e, _Retryable) else delay
            time.sleep(min(wait, 120) + random.random())
            delay = min(delay * 2, 60)


class _Retryable(Exception):
    def __init__(self, wait):
        self.wait = wait


def _reassemble(r):
    """Collect SSE chunks into one response: {choices, usage, model, id}."""
    content, reasoning, finish = [], [], None
    usage = {}
    resp_id, model = None, None
    for raw in r.iter_lines():
        if not raw:
            continue
        line = raw.decode("utf-8", errors="replace")  # never trust response charset guessing
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        chunk = json.loads(data)
        resp_id = resp_id or chunk.get("id")
        model = model or chunk.get("model")
        if chunk.get("usage"):
            usage = chunk["usage"]
        for choice in chunk.get("choices", []):
            delta = choice.get("delta") or {}
            if delta.get("content"):
                content.append(delta["content"])
            if delta.get("reasoning_content"):
                reasoning.append(delta["reasoning_content"])
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
    return {
        "id": resp_id,
        "model": model,
        "choices": [{"index": 0, "finish_reason": finish,
                     "message": {"role": "assistant",
                                 "content": "".join(content),
                                 "reasoning_content": "".join(reasoning)}}],
        "usage": usage,
    }
