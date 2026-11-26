"""Unit tests for H2 parser and tool loop (mocked LLM + search)."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from src.harness import get_harness
from src.harness.h2 import H2ToolLoop
from src.harness.parser import parse_step
from src.tools import registry


def test_parse_valid_tool_step() -> None:
    text = (
        "Thought: I should look up LoRA.\n"
        "Action: search_notes\n"
        'Action Input: {"query": "LoRA rank", "k": 2}'
    )
    parsed = parse_step(text)
    assert parsed == {
        "kind": "tool",
        "thought": "I should look up LoRA.",
        "name": "search_notes",
        "args": {"query": "LoRA rank", "k": 2},
    }


def test_parse_valid_final() -> None:
    text = (
        "Thought: I have enough.\n"
        "Final Answer: LoRA uses low-rank updates.\n"
        "Sources: LoRA_addendum.pdf p4"
    )
    parsed = parse_step(text)
    assert parsed["kind"] == "final"
    assert parsed["thought"] == "I have enough."
    assert "LoRA uses low-rank updates." in parsed["answer"]
    assert "Sources: LoRA_addendum.pdf p4" in parsed["answer"]


def test_parse_bad_json() -> None:
    text = (
        "Thought: search now\n"
        "Action: search_notes\n"
        "Action Input: {query: LoRA}"
    )
    parsed = parse_step(text)
    assert parsed["kind"] == "error"
    assert "not valid JSON" in parsed["message"]
    assert "WHY:" in parsed["message"]
    assert "FIX:" in parsed["message"]


def test_parse_missing_action() -> None:
    text = "Thought: I wonder what to do next."
    parsed = parse_step(text)
    assert parsed["kind"] == "error"
    assert "Missing Action" in parsed["message"]
    assert "WHY:" in parsed["message"]
    assert "FIX:" in parsed["message"]


def test_parse_empty_reply_is_error() -> None:
    parsed = parse_step("")
    assert parsed["kind"] == "error"
    assert "Empty model reply" in parsed["message"]
    assert "WHY:" in parsed["message"]
    assert "FIX:" in parsed["message"]

    parsed_ws = parse_step("   \n")
    assert parsed_ws["kind"] == "error"
    assert "Empty model reply" in parsed_ws["message"]


def test_parse_strips_think_block() -> None:
    text = (
        "<think>internal scratchpad</think>\n"
        "Thought: look it up\n"
        "Action: search_notes\n"
        'Action Input: {"query": "memory"}'
    )
    parsed = parse_step(text)
    assert parsed["kind"] == "tool"
    assert parsed["name"] == "search_notes"
    assert parsed["args"] == {"query": "memory"}
    assert "internal scratchpad" not in parsed["thought"]


def test_get_harness_h2() -> None:
    assert isinstance(get_harness("h2"), H2ToolLoop)


def _usage(n: int = 10) -> dict[str, int]:
    return {"prompt_tokens": n, "completion_tokens": 0, "total_tokens": n}


def _patch_search(monkeypatch: pytest.MonkeyPatch, chunks: list[dict]) -> MagicMock:
    mock_search = MagicMock(return_value=chunks)
    monkeypatch.setitem(registry.TOOLS["search_notes"], "fn", mock_search)
    return mock_search


def test_h2_search_then_final(monkeypatch: pytest.MonkeyPatch) -> None:
    chunks = [
        {
            "chunk_id": "a",
            "pdf": "LoRA_addendum.pdf",
            "page": 4,
            "score": 0.9,
            "text": "LoRA uses low-rank updates.",
        }
    ]
    mock_search = _patch_search(monkeypatch, chunks)

    replies = [
        (
            "Thought: search\n"
            "Action: search_notes\n"
            'Action Input: {"query": "LoRA"}',
            _usage(11),
        ),
        (
            "Thought: done\n"
            "Final Answer: LoRA uses low-rank updates.\n"
            "Sources: LoRA_addendum.pdf p4",
            _usage(22),
        ),
    ]
    mock_llm = MagicMock(side_effect=replies)
    monkeypatch.setattr("src.harness.h2.llm_with_usage", mock_llm)

    result = H2ToolLoop().answer(
        "What is LoRA?", run_id="test-h2-a", reply_type="answer"
    )

    mock_search.assert_called_once_with(query="LoRA")
    assert result["steps"] == 2
    assert result["tokens"] == 33
    assert result["retrieved"] == [{"pdf": "LoRA_addendum.pdf", "page": 4}]
    assert result["cited_pages"] == [{"pdf": "LoRA_addendum.pdf", "page": 4}]
    assert "LoRA uses low-rank updates." in result["answer"]
    assert mock_llm.call_count == 2


def test_h2_empty_reply_then_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    """Empty LLM text becomes an error observation; the loop can continue."""
    chunks = [
        {
            "chunk_id": "a",
            "pdf": "notes.pdf",
            "page": 1,
            "score": 0.9,
            "text": "Recovered fact.",
        }
    ]
    mock_search = _patch_search(monkeypatch, chunks)

    replies = [
        ("", _usage(2)),
        (
            "Thought: search now\n"
            "Action: search_notes\n"
            'Action Input: {"query": "fact"}',
            _usage(3),
        ),
        (
            "Thought: done\n"
            "Final Answer: Recovered fact.\n"
            "Sources: notes.pdf p1",
            _usage(4),
        ),
    ]
    message_snapshots: list[list[dict]] = []
    reply_iter = iter(replies)

    def fake_llm(messages: list, run_id: str = "default"):
        message_snapshots.append(list(messages))
        return next(reply_iter)

    monkeypatch.setattr("src.harness.h2.llm_with_usage", fake_llm)

    result = H2ToolLoop().answer("q?", run_id="test-h2-empty", reply_type="answer")

    assert mock_search.call_count == 1
    assert result["steps"] == 3
    assert "Recovered fact." in result["answer"]
    assert len(message_snapshots) == 3
    obs = message_snapshots[1][-1]["content"]
    assert "Empty model reply" in obs


def test_h2_unknown_tool_then_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    chunks = [
        {
            "chunk_id": "a",
            "pdf": "notes.pdf",
            "page": 1,
            "score": 0.8,
            "text": "A fact.",
        }
    ]
    mock_search = _patch_search(monkeypatch, chunks)

    replies = [
        (
            "Thought: try something\n"
            "Action: not_a_tool\n"
            'Action Input: {"query": "x"}',
            _usage(5),
        ),
        (
            "Thought: use search\n"
            "Action: search_notes\n"
            'Action Input: {"query": "x"}',
            _usage(6),
        ),
        (
            "Thought: finish\n"
            "Final Answer: A fact.\n"
            "Sources: notes.pdf p1",
            _usage(7),
        ),
    ]
    # Snapshot messages at call time — H2 mutates the same list after each call.
    message_snapshots: list[list[dict]] = []
    reply_iter = iter(replies)

    def fake_llm(messages: list, run_id: str = "default"):
        message_snapshots.append(list(messages))
        return next(reply_iter)

    monkeypatch.setattr("src.harness.h2.llm_with_usage", fake_llm)

    result = H2ToolLoop().answer("q?", run_id="test-h2-b", reply_type="answer")

    assert mock_search.call_count == 1
    assert result["steps"] == 3
    assert "A fact." in result["answer"]
    assert len(message_snapshots) == 3
    obs = message_snapshots[1][-1]["content"]
    assert "Unknown tool" in obs
    assert "not_a_tool" in obs


def test_h2_bad_tool_args_continues(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wrong kwargs become an observation; loop continues; bad_tool_args is traced."""
    chunks = [
        {
            "chunk_id": "a",
            "pdf": "notes.pdf",
            "page": 1,
            "score": 0.8,
            "text": "A fact.",
        }
    ]
    # Real signature required: MagicMock accepts any kwargs and would skip bind.
    calls: list[dict] = []

    def fake_search(query: str, k: int = 4):
        calls.append({"query": query, "k": k})
        return chunks

    monkeypatch.setitem(registry.TOOLS["search_notes"], "fn", fake_search)

    replies = [
        (
            "Thought: search with wrong key\n"
            "Action: search_notes\n"
            'Action Input: {"q": "LoRA"}',
            _usage(5),
        ),
        (
            "Thought: use the right key\n"
            "Action: search_notes\n"
            'Action Input: {"query": "LoRA"}',
            _usage(6),
        ),
        (
            "Thought: finish\n"
            "Final Answer: A fact.\n"
            "Sources: notes.pdf p1",
            _usage(7),
        ),
    ]
    message_snapshots: list[list[dict]] = []
    reply_iter = iter(replies)

    def fake_llm(messages: list, run_id: str = "default"):
        message_snapshots.append(list(messages))
        return next(reply_iter)

    monkeypatch.setattr("src.harness.h2.llm_with_usage", fake_llm)

    result = H2ToolLoop().answer(
        "q?", run_id="test-h2-bad-args", reply_type="answer"
    )

    assert calls == [{"query": "LoRA", "k": 4}]
    assert result["steps"] == 3
    assert "A fact." in result["answer"]
    assert len(message_snapshots) == 3
    obs = message_snapshots[1][-1]["content"]
    assert "Observation:" in obs
    assert "Bad arguments for search_notes" in obs
    assert "['q']" in obs
    assert "query" in obs

    from src import trace

    lines = (trace.TRACES_DIR / "test-h2-bad-args.jsonl").read_text(
        encoding="utf-8"
    ).splitlines()
    labeled = [
        json.loads(line)
        for line in lines
        if json.loads(line).get("kind") == "bad_tool_args"
    ]
    assert len(labeled) == 1
    assert labeled[0]["data"]["label"] == "bad_tool_args"
    assert labeled[0]["data"]["tool"] == "search_notes"
    assert labeled[0]["data"]["got"] == ["q"]
    assert "query" in labeled[0]["data"]["expected"]


def test_h2_same_action_twice_stopped(monkeypatch: pytest.MonkeyPatch) -> None:
    chunks = [
        {
            "chunk_id": "a",
            "pdf": "notes.pdf",
            "page": 2,
            "score": 0.7,
            "text": "same hit",
        }
    ]
    mock_search = _patch_search(monkeypatch, chunks)

    same = (
        "Thought: again\n"
        "Action: search_notes\n"
        'Action Input: {"query": "repeat"}'
    )
    replies = [
        (same, _usage(3)),
        (same, _usage(4)),
    ]
    mock_llm = MagicMock(side_effect=replies)
    monkeypatch.setattr("src.harness.h2.llm_with_usage", mock_llm)

    result = H2ToolLoop().answer("q?", run_id="test-h2-c", reply_type="answer")

    assert mock_search.call_count == 1
    assert result["answer"] == "Stopped: repeated the same action."
    assert result["steps"] == 2
    assert result["retrieved"] == [{"pdf": "notes.pdf", "page": 2}]


def test_h2_never_finishes_stops_at_6(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_search = _patch_search(monkeypatch, [])

    replies = [
        (
            f"Thought: step {i}\n"
            "Action: search_notes\n"
            f'Action Input: {{"query": "q{i}"}}',
            _usage(1),
        )
        for i in range(6)
    ]
    mock_llm = MagicMock(side_effect=replies)
    monkeypatch.setattr("src.harness.h2.llm_with_usage", mock_llm)

    result = H2ToolLoop().answer(
        "endless?", run_id="test-h2-d", reply_type="answer"
    )

    assert mock_llm.call_count == 6
    assert mock_search.call_count == 6
    assert result["answer"] == "No answer within 6 steps."
    assert result["steps"] == 6
    assert result["tokens"] == 6
