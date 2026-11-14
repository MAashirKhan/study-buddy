"""Cached OpenAI-compatible LLM client (requests only; no SDK)."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

import requests

from src import config
from src import trace

CACHE_PATH: Path = Path("data/cache.sqlite")

_MAX_ATTEMPTS = 5
_RETRY_STATUS = {429} | set(range(500, 600))
_RETRY_IN_SEC = re.compile(
    r"try again in\s+(\d+(?:\.\d+)?)\s*s",
    re.IGNORECASE,
)
_RETRY_IN_MS = re.compile(
    r"(?:try again in\s+)?(\d+(?:\.\d+)?)\s*ms",
    re.IGNORECASE,
)
_REQUEST_TOO_LARGE = re.compile(r"Request too large", re.IGNORECASE)


def _cache_key(messages: list[dict[str, Any]], max_tokens: int) -> str:
    payload = {
        "model": config.MODEL,
        "temperature": config.TEMPERATURE,
        "max_tokens": max_tokens,
        "messages": messages,
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _connect() -> sqlite3.Connection:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(CACHE_PATH)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS cache ("
        "  key TEXT PRIMARY KEY,"
        "  reply TEXT NOT NULL,"
        "  usage_json TEXT"
        ")"
    )
    return conn


def _cache_get(key: str) -> tuple[str, dict[str, Any] | None] | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT reply, usage_json FROM cache WHERE key = ?",
            (key,),
        ).fetchone()
    if row is None:
        return None
    reply, usage_json = row
    usage = json.loads(usage_json) if usage_json else None
    return reply, usage


def _cache_put(key: str, reply: str, usage: dict[str, Any] | None) -> None:
    usage_json = json.dumps(usage) if usage is not None else None
    with _connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO cache (key, reply, usage_json) VALUES (?, ?, ?)",
            (key, reply, usage_json),
        )
        conn.commit()


def _endpoint() -> str:
    return f"{config.BASE_URL.rstrip('/')}/chat/completions"


def _http_error(response: requests.Response, url: str) -> RuntimeError:
    body = (response.text or "")[:300]
    return RuntimeError(
        f"LLM HTTP {response.status_code} for {url} "
        f"(model={config.MODEL}): {body}"
    )


def _response_body_text(response: requests.Response) -> str:
    text = getattr(response, "text", "") or ""
    return text if isinstance(text, str) else str(text)


def _parse_retry_after_value(raw: Any) -> float | None:
    """Parse Retry-After only from real ints/floats/strings (not MagicMock)."""
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str):
        try:
            return float(raw.strip())
        except ValueError:
            return None
    return None


def _retry_hint_seconds(response: requests.Response) -> float | None:
    """
    Wait hint from Retry-After header, else body ``try again in <N>s`` / ``<N>ms``.
    Returns None when no usable hint is present.
    """
    headers = getattr(response, "headers", None)
    if headers is not None:
        getter = getattr(headers, "get", None)
        raw = None
        if callable(getter):
            raw = getter("Retry-After")
            if raw is None:
                raw = getter("retry-after")
        parsed = _parse_retry_after_value(raw)
        if parsed is not None:
            return parsed

    body = _response_body_text(response)
    match_s = _RETRY_IN_SEC.search(body)
    if match_s:
        return float(match_s.group(1))
    match_ms = _RETRY_IN_MS.search(body)
    if match_ms:
        return float(match_ms.group(1)) / 1000.0
    return None


def _retry_delay_seconds(response: requests.Response, attempt: int) -> float:
    """Sleep max(hint, exponential backoff), capped at 60s."""
    backoff = float(2**attempt)
    hint = _retry_hint_seconds(response)
    if hint is None:
        delay = backoff
    else:
        delay = max(hint, backoff)
    return min(60.0, delay)


def _is_request_too_large(response: requests.Response) -> bool:
    return bool(_REQUEST_TOO_LARGE.search(_response_body_text(response)))


def _post_chat(
    messages: list[dict[str, Any]],
    max_tokens: int,
) -> tuple[str, dict[str, Any] | None]:
    headers = {
        "Authorization": f"Bearer {config.API_KEY}",
        "Content-Type": "application/json",
    }
    body = {
        "model": config.MODEL,
        "messages": messages,
        "temperature": config.TEMPERATURE,
        "max_tokens": max_tokens,
    }
    url = _endpoint()

    for attempt in range(_MAX_ATTEMPTS):
        response = requests.post(url, headers=headers, json=body, timeout=60)
        if 200 <= response.status_code < 300:
            payload = response.json()
            text = payload["choices"][0]["message"]["content"]
            usage = payload.get("usage")
            return text, usage

        # Hard failure: OTPM/request size cap — retrying will not help.
        if response.status_code == 429 and _is_request_too_large(response):
            raise _http_error(response, url)

        if response.status_code in _RETRY_STATUS and attempt < _MAX_ATTEMPTS - 1:
            delay = _retry_delay_seconds(response, attempt)
            time.sleep(delay)
            continue

        raise _http_error(response, url)

    raise RuntimeError(f"LLM request failed for {url} (model={config.MODEL})")


def llm_with_usage(
    messages: list[dict[str, Any]],
    run_id: str = "default",
    max_tokens: int | None = None,
) -> tuple[str, dict[str, Any] | None]:
    """Return (text, usage). Uses SQLite cache; logs every call to trace."""
    tokens = config.MAX_TOKENS if max_tokens is None else max_tokens
    key = _cache_key(messages, max_tokens=tokens)
    cached = _cache_get(key)
    if cached is not None:
        text, usage = cached
        trace.log(
            run_id=run_id,
            step="completion",
            kind="llm",
            data={"cache_hit": True, "model": config.MODEL, "max_tokens": tokens},
            tokens=usage,
        )
        return text, usage

    text, usage = _post_chat(messages, max_tokens=tokens)
    _cache_put(key, text, usage)
    trace.log(
        run_id=run_id,
        step="completion",
        kind="llm",
        data={"cache_hit": False, "model": config.MODEL, "max_tokens": tokens},
        tokens=usage,
    )
    return text, usage


def llm(
    messages: list[dict[str, Any]],
    run_id: str = "default",
    max_tokens: int | None = None,
) -> str:
    """Return reply text only."""
    text, _usage = llm_with_usage(
        messages,
        run_id=run_id,
        max_tokens=max_tokens,
    )
    return text
