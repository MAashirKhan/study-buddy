"""Cached OpenAI-compatible LLM client (requests only; no SDK)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

import requests

from src import config
from src import trace

CACHE_PATH: Path = Path("data/cache.sqlite")

_MAX_ATTEMPTS = 3
_RETRY_STATUS = {429} | set(range(500, 600))


def _cache_key(messages: list[dict[str, Any]]) -> str:
    payload = {
        "model": config.MODEL,
        "temperature": config.TEMPERATURE,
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


def _post_chat(messages: list[dict[str, Any]]) -> tuple[str, dict[str, Any] | None]:
    headers = {
        "Authorization": f"Bearer {config.API_KEY}",
        "Content-Type": "application/json",
    }
    body = {
        "model": config.MODEL,
        "messages": messages,
        "temperature": config.TEMPERATURE,
        "max_tokens": config.MAX_TOKENS,
    }
    url = _endpoint()

    for attempt in range(_MAX_ATTEMPTS):
        response = requests.post(url, headers=headers, json=body, timeout=60)
        if 200 <= response.status_code < 300:
            payload = response.json()
            text = payload["choices"][0]["message"]["content"]
            usage = payload.get("usage")
            return text, usage

        if response.status_code in _RETRY_STATUS and attempt < _MAX_ATTEMPTS - 1:
            time.sleep(2**attempt)
            continue

        raise _http_error(response, url)

    raise RuntimeError(f"LLM request failed for {url} (model={config.MODEL})")


def llm_with_usage(
    messages: list[dict[str, Any]],
    run_id: str = "default",
) -> tuple[str, dict[str, Any] | None]:
    """Return (text, usage). Uses SQLite cache; logs every call to trace."""
    key = _cache_key(messages)
    cached = _cache_get(key)
    if cached is not None:
        text, usage = cached
        trace.log(
            run_id=run_id,
            step="completion",
            kind="llm",
            data={"cache_hit": True, "model": config.MODEL},
            tokens=usage,
        )
        return text, usage

    text, usage = _post_chat(messages)
    _cache_put(key, text, usage)
    trace.log(
        run_id=run_id,
        step="completion",
        kind="llm",
        data={"cache_hit": False, "model": config.MODEL},
        tokens=usage,
    )
    return text, usage


def llm(messages: list[dict[str, Any]], run_id: str = "default") -> str:
    """Return reply text only."""
    text, _usage = llm_with_usage(messages, run_id=run_id)
    return text
