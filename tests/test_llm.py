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
    content: str = "hello",
    usage: dict | None = None,
) -> MagicMock:
    response = MagicMock()
    response.status_code = status_code
    if usage is None:
        usage = {
            "prompt_tokens": 3,
            "completion_tokens": 1,
            "total_tokens": 4,
        }
    response.json.return_value = {
        "choices": [{"message": {"content": content}}],
        "usage": usage,
    }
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
    mock_post = MagicMock(return_value=_fake_response(content="cached-reply"))
    monkeypatch.setattr(llm.requests, "post", mock_post)

    messages = [{"role": "user", "content": "hi"}]
    first = llm.llm(messages, run_id="cache-hit")
    second = llm.llm(messages, run_id="cache-hit")

    assert first == "cached-reply"
    assert second == "cached-reply"
    assert mock_post.call_count == 1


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
    assert sleeps and sleeps[0] >= 6.5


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
