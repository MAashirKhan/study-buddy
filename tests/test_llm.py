"""Unit tests for src.llm (mocked HTTP; tmp cache + traces)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src import config
from src import llm
from src import trace


def _fake_response(
    status_code: int = 200,
    content: str | None = "hello",
    usage: dict | None = None,
    *,
    finish_reason: str | None = None,
    omit_content: bool = False,
) -> MagicMock:
    response = MagicMock()
    response.status_code = status_code
    if usage is None:
        usage = {
            "prompt_tokens": 3,
            "completion_tokens": 1,
            "total_tokens": 4,
        }
    message: dict = {}
    if not omit_content:
        message["content"] = content
    choice: dict = {"message": message}
    if finish_reason is not None:
        choice["finish_reason"] = finish_reason
    payload = {
        "choices": [choice],
        "usage": usage,
    }
    response.json.return_value = payload
    response.text = json.dumps(payload)
    if status_code >= 400:
        response.raise_for_status.side_effect = Exception(f"HTTP {status_code}")
    else:
        response.raise_for_status.return_value = None
    return response


@pytest.fixture
def isolated_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    cache_path = tmp_path / "cache.sqlite"
    traces_dir = tmp_path / "traces"
    monkeypatch.setattr(llm, "CACHE_PATH", cache_path)
    monkeypatch.setattr(trace, "TRACES_DIR", traces_dir)
    monkeypatch.setattr(llm, "MIN_INTERVAL_S", 0.0)
    monkeypatch.setattr(llm, "_last_api_call_at", None)
    monkeypatch.setattr(llm, "REASONING_EFFORT", None)
    monkeypatch.setattr(config, "API_KEY", "test-key")
    monkeypatch.setattr(config, "BASE_URL", "https://example.com/v1")
    monkeypatch.setattr(config, "MODEL", "test-model")
    monkeypatch.setattr(config, "TEMPERATURE", 0)
    monkeypatch.setattr(config, "MAX_TOKENS", 800)
    return tmp_path


def test_second_identical_call_is_cache_hit(
    isolated_paths: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    usage = {"prompt_tokens": 11, "completion_tokens": 2, "total_tokens": 13}
    mock_post = MagicMock(
        return_value=_fake_response(content="cached-reply", usage=usage)
    )
    monkeypatch.setattr(llm.requests, "post", mock_post)

    messages = [{"role": "user", "content": "hi"}]
    first, usage_miss = llm.llm_with_usage(messages, run_id="cache-hit")
    second, usage_hit = llm.llm_with_usage(messages, run_id="cache-hit")

    assert first == "cached-reply"
    assert second == "cached-reply"
    assert mock_post.call_count == 1
    assert usage_miss is not None and usage_miss["total_tokens"] == 13
    assert usage_hit is not None and usage_hit["total_tokens"] == 13

    rows = [
        json.loads(line)
        for line in (trace.TRACES_DIR / "cache-hit.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert rows[0]["data"]["cache_hit"] is False
    assert rows[1]["data"]["cache_hit"] is True
    assert rows[1]["tokens"]["total_tokens"] == 13


def test_different_messages_are_cache_miss(
    isolated_paths: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_post = MagicMock(
        side_effect=[
            _fake_response(content="one"),
            _fake_response(content="two"),
        ]
    )
    monkeypatch.setattr(llm.requests, "post", mock_post)

    a = llm.llm([{"role": "user", "content": "a"}], run_id="miss")
    b = llm.llm([{"role": "user", "content": "b"}], run_id="miss")

    assert a == "one"
    assert b == "two"
    assert mock_post.call_count == 2


def test_trace_line_is_written(
    isolated_paths: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_post = MagicMock(return_value=_fake_response(content="traced"))
    monkeypatch.setattr(llm.requests, "post", mock_post)

    run_id = "trace-run"
    llm.llm([{"role": "user", "content": "trace me"}], run_id=run_id)

    trace_file = trace.TRACES_DIR / f"{run_id}.jsonl"
    assert trace_file.is_file()
    with trace_file.open(encoding="utf-8") as fh:
        lines = fh.read().strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["kind"] == "llm"
    assert record["run_id"] == run_id
    assert record["data"]["cache_hit"] is False
    assert record["tokens"]["total_tokens"] == 4


def test_429_is_retried(
    isolated_paths: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(llm.time, "sleep", lambda seconds: sleeps.append(seconds))
    limited = _fake_response(status_code=429)
    limited.text = (
        'Rate limit reached. Please try again in 6.5s. Need more tokens?'
    )
    mock_post = MagicMock(
        side_effect=[
            limited,
            _fake_response(content="after-retry"),
        ]
    )
    monkeypatch.setattr(llm.requests, "post", mock_post)

    text = llm.llm([{"role": "user", "content": "retry"}], run_id="retry-429")

    assert text == "after-retry"
    assert mock_post.call_count == 2
    # Schedule floor is 10s; hint 6.5s → wait max(10, 6.5) = 10.
    assert sleeps and sleeps[0] >= 10.0


def test_503_then_503_then_200_logs_retries(
    isolated_paths: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(llm.time, "sleep", lambda seconds: sleeps.append(seconds))
    busy = _fake_response(status_code=503)
    busy.text = "model is currently experiencing high demand"
    mock_post = MagicMock(
        side_effect=[
            busy,
            busy,
            _fake_response(content="ok-after-503"),
        ]
    )
    monkeypatch.setattr(llm.requests, "post", mock_post)

    text = llm.llm([{"role": "user", "content": "busy"}], run_id="retry-503")
    assert text == "ok-after-503"
    assert mock_post.call_count == 3
    assert sleeps == [10.0, 30.0]

    trace_file = trace.TRACES_DIR / "retry-503.jsonl"
    rows = [
        json.loads(line)
        for line in trace_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    kinds = [r["kind"] for r in rows]
    assert kinds.count("llm_retry") == 2
    assert kinds.count("llm") == 1
    assert rows[0]["data"] == {"status": 503, "attempt": 1, "wait_s": 10.0}
    assert rows[1]["data"] == {"status": 503, "attempt": 2, "wait_s": 30.0}
    assert rows[2]["kind"] == "llm"
    assert rows[2]["data"]["cache_hit"] is False


def test_four_503_raises(
    isolated_paths: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(llm.time, "sleep", lambda seconds: sleeps.append(seconds))
    busy = _fake_response(status_code=503)
    busy.text = "model is currently experiencing high demand"
    mock_post = MagicMock(return_value=busy)
    monkeypatch.setattr(llm.requests, "post", mock_post)

    with pytest.raises(RuntimeError, match="LLM HTTP 503"):
        llm.llm([{"role": "user", "content": "always-busy"}], run_id="fail-503")

    assert mock_post.call_count == 4
    assert sleeps == [10.0, 30.0, 60.0]
    trace_file = trace.TRACES_DIR / "fail-503.jsonl"
    rows = [
        json.loads(line)
        for line in trace_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 3
    assert all(r["kind"] == "llm_retry" for r in rows)
    assert "llm" not in {r["kind"] for r in rows}


def test_400_is_not_retried(
    isolated_paths: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(llm.time, "sleep", lambda seconds: sleeps.append(seconds))
    bad = _fake_response(status_code=400)
    bad.text = "bad request"
    mock_post = MagicMock(return_value=bad)
    monkeypatch.setattr(llm.requests, "post", mock_post)

    with pytest.raises(RuntimeError, match="LLM HTTP 400"):
        llm.llm([{"role": "user", "content": "bad"}], run_id="no-retry-400")

    assert mock_post.call_count == 1
    assert sleeps == []
    trace_file = trace.TRACES_DIR / "no-retry-400.jsonl"
    assert not trace_file.exists() or not trace_file.read_text(encoding="utf-8").strip()


def test_max_tokens_is_part_of_cache_key(
    isolated_paths: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_post = MagicMock(
        side_effect=[
            _fake_response(content="short"),
            _fake_response(content="long"),
        ]
    )
    monkeypatch.setattr(llm.requests, "post", mock_post)

    messages = [{"role": "user", "content": "same"}]
    a = llm.llm(messages, run_id="tok", max_tokens=100)
    b = llm.llm(messages, run_id="tok", max_tokens=2000)

    assert a == "short"
    assert b == "long"
    assert mock_post.call_count == 2
    assert mock_post.call_args_list[0].kwargs["json"]["max_tokens"] == 100
    assert mock_post.call_args_list[1].kwargs["json"]["max_tokens"] == 2000


def test_429_uses_gemini_retry_delay(
    isolated_paths: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(llm.time, "sleep", lambda seconds: sleeps.append(seconds))
    limited = _fake_response(status_code=429)
    limited.text = json.dumps(
        {
            "error": {
                "code": 429,
                "message": "Resource exhausted",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": "8s",
                    }
                ],
            }
        }
    )
    mock_post = MagicMock(
        side_effect=[
            limited,
            _fake_response(content="after-gemini-delay"),
        ]
    )
    monkeypatch.setattr(llm.requests, "post", mock_post)

    text = llm.llm(
        [{"role": "user", "content": "gemini-delay"}],
        run_id="retry-delay",
    )

    assert text == "after-gemini-delay"
    assert mock_post.call_count == 2
    assert sleeps and sleeps[0] >= 8.0
    assert sleeps[0] <= 60.0


def test_429_per_day_quota_does_not_retry(
    isolated_paths: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(llm.time, "sleep", lambda seconds: sleeps.append(seconds))
    limited = _fake_response(status_code=429)
    quota_id = "GenerateRequestsPerDayPerProjectPerModel-FreeTier"
    limited.text = json.dumps(
        {
            "error": {
                "code": 429,
                "message": "Quota exceeded",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [{"quotaId": quota_id}],
                    }
                ],
            }
        }
    )
    mock_post = MagicMock(return_value=limited)
    monkeypatch.setattr(llm.requests, "post", mock_post)

    with pytest.raises(RuntimeError, match="Daily quota exhausted") as exc_info:
        llm.llm([{"role": "user", "content": "quota"}], run_id="per-day")

    assert quota_id in str(exc_info.value)
    assert "daily reset" in str(exc_info.value)
    assert mock_post.call_count == 1
    assert sleeps == []


def test_min_interval_throttles_real_calls(
    isolated_paths: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(llm, "MIN_INTERVAL_S", 2.0)
    monkeypatch.setattr(llm, "_last_api_call_at", None)

    clock = {"t": 100.0}
    sleeps: list[float] = []

    def fake_monotonic() -> float:
        return clock["t"]

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock["t"] += seconds

    monkeypatch.setattr(llm.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(llm.time, "sleep", fake_sleep)

    mock_post = MagicMock(
        side_effect=[
            _fake_response(content="first"),
            _fake_response(content="second"),
        ]
    )
    monkeypatch.setattr(llm.requests, "post", mock_post)

    a = llm.llm([{"role": "user", "content": "t1"}], run_id="throttle")
    # Only 0.5s since the first call's throttle stamp.
    clock["t"] = 100.5
    b = llm.llm([{"role": "user", "content": "t2"}], run_id="throttle")

    assert a == "first"
    assert b == "second"
    assert mock_post.call_count == 2
    assert sleeps == [1.5]

    # Cache hit must not throttle or call the API again.
    sleeps.clear()
    again = llm.llm([{"role": "user", "content": "t1"}], run_id="throttle")
    assert again == "first"
    assert mock_post.call_count == 2
    assert sleeps == []


def test_empty_content_length_retries_with_double_max_tokens(
    isolated_paths: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty = _fake_response(omit_content=True, finish_reason="length")
    ok = _fake_response(content="recovered", finish_reason="stop")
    mock_post = MagicMock(side_effect=[empty, ok])
    monkeypatch.setattr(llm.requests, "post", mock_post)

    text, usage = llm.llm_with_usage(
        [{"role": "user", "content": "cut off"}],
        run_id="empty-length",
        max_tokens=100,
    )

    assert text == "recovered"
    assert usage is not None
    assert usage["finish_reason"] == "stop"
    assert mock_post.call_count == 2
    assert mock_post.call_args_list[0].kwargs["json"]["max_tokens"] == 100
    assert mock_post.call_args_list[1].kwargs["json"]["max_tokens"] == 200

    trace_file = trace.TRACES_DIR / "empty-length.jsonl"
    kinds = [
        json.loads(line)["kind"]
        for line in trace_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert "llm_empty" in kinds


def test_empty_content_still_empty_returns_blank_and_not_cached(
    isolated_paths: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty = _fake_response(omit_content=True, finish_reason="length")
    mock_post = MagicMock(side_effect=[empty, empty, _fake_response(content="later")])
    monkeypatch.setattr(llm.requests, "post", mock_post)

    messages = [{"role": "user", "content": "still-empty"}]
    text, usage = llm.llm_with_usage(messages, run_id="empty-again", max_tokens=50)

    assert text == ""
    assert usage is not None
    assert usage["finish_reason"] == "length"
    # Initial call + one length retry (doubled max_tokens), then stop.
    assert mock_post.call_count == 2
    assert mock_post.call_args_list[0].kwargs["json"]["max_tokens"] == 50
    assert mock_post.call_args_list[1].kwargs["json"]["max_tokens"] == 100

    # Empty reply must not be cached — a later call hits the network again.
    again = llm.llm(messages, run_id="empty-again", max_tokens=50)
    assert again == "later"
    assert mock_post.call_count == 3


def test_reasoning_effort_sent_only_when_set(
    isolated_paths: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_post = MagicMock(
        side_effect=[
            _fake_response(content="no-effort"),
            _fake_response(content="with-effort"),
        ]
    )
    monkeypatch.setattr(llm.requests, "post", mock_post)

    messages = [{"role": "user", "content": "effort"}]
    monkeypatch.setattr(llm, "REASONING_EFFORT", None)
    a = llm.llm(messages, run_id="effort")
    assert a == "no-effort"
    body0 = mock_post.call_args_list[0].kwargs["json"]
    assert "reasoning_effort" not in body0

    monkeypatch.setattr(llm, "REASONING_EFFORT", "low")
    b = llm.llm(messages, run_id="effort")
    assert b == "with-effort"
    body1 = mock_post.call_args_list[1].kwargs["json"]
    assert body1["reasoning_effort"] == "low"
    # Different cache key when reasoning_effort is set.
    assert mock_post.call_count == 2
