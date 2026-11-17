"""Shared pytest fixtures: keep tests from writing into real traces/cache."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolate_trace_and_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    """
    Point LLM cache and JSONL traces at a per-test tmp directory.

    Real runs write to traces/{run_id}.jsonl and data/cache.sqlite; harness
    unit tests must not append to those files (Step 12 metrics).
    """
    traces_dir = tmp_path / "traces"
    cache_path = tmp_path / "cache.sqlite"
    monkeypatch.setattr("src.trace.TRACES_DIR", traces_dir)
    monkeypatch.setattr("src.llm.CACHE_PATH", cache_path)
    return tmp_path
