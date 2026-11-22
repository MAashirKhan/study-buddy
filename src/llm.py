"""Cached OpenAI-compatible LLM client (requests only; no SDK)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

import requests

from src import config
from src import trace

CACHE_PATH: Path = Path("data/cache.sqlite")

# Transient HTTP + connection/timeouts: 4 tries, waits between them.
_MAX_ATTEMPTS = 4
_RETRY_WAITS_S: tuple[float, ...] = (10.0, 30.0, 60.0)
_TRANSIENT_STATUS = frozenset({500, 502, 503, 504})
_RETRY_STATUS = frozenset({429}) | _TRANSIENT_STATUS
_NO_RETRY_STATUS = frozenset({400, 401, 403, 404})
_RETRY_IN_SEC = re.compile(
    r"try again in\s+(\d+(?:\.\d+)?)\s*s",
    re.IGNORECASE,
)
_RETRY_IN_MS = re.compile(
    r"(?:try again in\s+)?(\d+(?:\.\d+)?)\s*ms",
    re.IGNORECASE,
)
# Gemini RetryInfo: "retryDelay": "8s" (or "8.5s") in the JSON error body.
_RETRY_DELAY_JSON = re.compile(
    r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)\s*s"',
    re.IGNORECASE,
)
_QUOTA_ID = re.compile(r'"quotaId"\s*:\s*"([^"]+)"', re.IGNORECASE)
_REQUEST_TOO_LARGE = re.compile(r"Request too large", re.IGNORECASE)

# Client-side gap between real API calls (cache hits skip this).
MIN_INTERVAL_S: float = float(os.getenv("LLM_MIN_INTERVAL_S", "0") or 0)
_last_api_call_at: float | None = None

# Optional Gemini / OpenAI-style reasoning knob (omit from requests when unset).
_raw_effort = os.getenv("LLM_REASONING_EFFORT")
REASONING_EFFORT: str | None = (
    _raw_effort.strip() if _raw_effort and _raw_effort.strip() else None
)


def _cache_key(messages: list[dict[str, Any]], max_tokens: int) -> str:
    payload: dict[str, Any] = {
        "model": config.MODEL,
        "temperature": config.TEMPERATURE,
        "max_tokens": max_tokens,
        "messages": messages,
    }
    if REASONING_EFFORT:
        payload["reasoning_effort"] = REASONING_EFFORT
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
    Wait hint from Retry-After header, else body
    ``try again in <N>s`` / ``"retryDelay": "<N>s"`` / ``<N>ms``.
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
    match_delay = _RETRY_DELAY_JSON.search(body)
    if match_delay:
        return float(match_delay.group(1))
    match_ms = _RETRY_IN_MS.search(body)
    if match_ms:
        return float(match_ms.group(1)) / 1000.0
    return None


def _retry_wait_seconds(
    attempt: int,
    response: requests.Response | None = None,
) -> float:
    """
    Wait before the next try after a failed attempt (0-based).

    Schedule: 10s, 30s, 60s. If a Retry-After / body hint is present, use
    ``max(schedule, hint)`` (uncapped beyond the hint — schedule already ≤60).
    """
    idx = min(max(int(attempt), 0), len(_RETRY_WAITS_S) - 1)
    scheduled = float(_RETRY_WAITS_S[idx])
    if response is None:
        return scheduled
    hint = _retry_hint_seconds(response)
    if hint is None:
        return scheduled
    return max(scheduled, float(hint))


def _is_request_too_large(response: requests.Response) -> bool:
    return bool(_REQUEST_TOO_LARGE.search(_response_body_text(response)))


def _daily_quota_id(response: requests.Response) -> str | None:
    """Return a quotaId containing ``PerDay`` if present in a 429 body."""
    body = _response_body_text(response)
    for match in _QUOTA_ID.finditer(body):
        quota_id = match.group(1)
        if "PerDay" in quota_id:
            return quota_id
    return None


def _log_llm_retry(
    run_id: str,
    *,
    status: int | str,
    attempt: int,
    wait_s: float,
) -> None:
    """Trace a failed attempt; not a cost line (metrics count kind \"llm\" only)."""
    trace.log(
        run_id=run_id,
        step="retry",
        kind="llm_retry",
        data={
            "status": status,
            "attempt": int(attempt),
            "wait_s": float(wait_s),
        },
    )


def _throttle() -> None:
    """Enforce ``MIN_INTERVAL_S`` between real API calls."""
    global _last_api_call_at
    interval = float(MIN_INTERVAL_S)
    if interval > 0 and _last_api_call_at is not None:
        elapsed = time.monotonic() - _last_api_call_at
        remaining = interval - elapsed
        if remaining > 0:
            time.sleep(remaining)
    _last_api_call_at = time.monotonic()


def _usage_with_finish(
    usage: dict[str, Any] | None,
    finish_reason: Any,
) -> dict[str, Any]:
    out: dict[str, Any] = dict(usage) if isinstance(usage, dict) else {}
    out["finish_reason"] = finish_reason
    return out


def _post_chat(
    messages: list[dict[str, Any]],
    max_tokens: int,
    run_id: str = "default",
) -> tuple[str, dict[str, Any] | None]:
    headers = {
        "Authorization": f"Bearer {config.API_KEY}",
        "Content-Type": "application/json",
    }
    url = _endpoint()
    current_max = max_tokens
    length_retried = False

    for attempt in range(_MAX_ATTEMPTS):
        body: dict[str, Any] = {
            "model": config.MODEL,
            "messages": messages,
            "temperature": config.TEMPERATURE,
            "max_tokens": current_max,
        }
        if REASONING_EFFORT:
            body["reasoning_effort"] = REASONING_EFFORT

        _throttle()
        try:
            response = requests.post(url, headers=headers, json=body, timeout=60)
        except (requests.Timeout, requests.ConnectionError) as exc:
            status_label = (
                "timeout"
                if isinstance(exc, requests.Timeout)
                else "connection_error"
            )
            if attempt < _MAX_ATTEMPTS - 1:
                wait_s = _retry_wait_seconds(attempt, None)
                _log_llm_retry(
                    run_id,
                    status=status_label,
                    attempt=attempt + 1,
                    wait_s=wait_s,
                )
                time.sleep(wait_s)
                continue
            raise RuntimeError(
                f"LLM {status_label} for {url} (model={config.MODEL}) "
                f"after {_MAX_ATTEMPTS} attempts: {exc}"
            ) from exc

        if 200 <= response.status_code < 300:
            payload = response.json()
            choice = payload["choices"][0]
            message = choice.get("message") or {}
            text = message.get("content") or ""
            if not isinstance(text, str):
                text = str(text)
            finish_reason = choice.get("finish_reason")
            usage = _usage_with_finish(payload.get("usage"), finish_reason)

            if text:
                return text, usage

            raw_attr = getattr(response, "text", None)
            if isinstance(raw_attr, str) and raw_attr:
                raw = raw_attr
            else:
                raw = json.dumps(payload, ensure_ascii=False)
            trace.log(
                run_id=run_id,
                step="completion",
                kind="llm_empty",
                data={
                    "finish_reason": finish_reason,
                    "raw": raw[:500],
                    "max_tokens": current_max,
                },
                tokens=usage,
            )

            if finish_reason == "length" and not length_retried:
                length_retried = True
                current_max = current_max * 2
                continue

            return "", usage

        # Hard failures — never retry.
        if response.status_code in _NO_RETRY_STATUS:
            raise _http_error(response, url)

        if _is_request_too_large(response):
            raise _http_error(response, url)

        # Hard failure: daily quota — wait until the daily reset.
        if response.status_code == 429:
            quota_id = _daily_quota_id(response)
            if quota_id is not None:
                raise RuntimeError(
                    "Daily quota exhausted; try again after the daily reset "
                    f"({quota_id})"
                )

        if response.status_code in _RETRY_STATUS and attempt < _MAX_ATTEMPTS - 1:
            wait_s = _retry_wait_seconds(attempt, response)
            _log_llm_retry(
                run_id,
                status=int(response.status_code),
                attempt=attempt + 1,
                wait_s=wait_s,
            )
            time.sleep(wait_s)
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

    text, usage = _post_chat(messages, max_tokens=tokens, run_id=run_id)
    # Never cache an empty reply (Gemini sometimes returns no content).
    if text:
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
