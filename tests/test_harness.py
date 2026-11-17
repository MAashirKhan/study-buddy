"""Unit tests for harness base helpers and H0/H1 (mocked LLM + search)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.harness import get_harness
from src.harness.base import parse_pages
from src.harness.h0 import H0SingleCall
from src.harness.h1 import H1RetrieveThenAnswer


def test_parse_pages_good_line() -> None:
    text = (
        "LoRA adapts low-rank matrices.\n"
        "Sources: LoRA_addendum.pdf p4; topic10_memory.pdf p5"
    )
    assert parse_pages(text) == [
        {"pdf": "LoRA_addendum.pdf", "page": 4},
        {"pdf": "topic10_memory.pdf", "page": 5},
    ]


def test_parse_pages_missing_line() -> None:
    assert parse_pages("Just an answer with no sources.") == []
    assert parse_pages("") == []


def test_parse_pages_malformed_line() -> None:
    assert parse_pages("Sources: not-valid") == []
    assert parse_pages("Sources: foo.pdf") == []
    assert parse_pages("Sources: foo.pdf pX") == []
    assert parse_pages("Sources: foo.pdf p4; bad") == []


def test_get_harness_h0_h1() -> None:
    assert isinstance(get_harness("h0"), H0SingleCall)
    assert isinstance(get_harness("h1"), H1RetrieveThenAnswer)
    with pytest.raises(ValueError):
        get_harness("h99")


def test_h0_single_call_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    mock_llm = MagicMock(return_value=("brief answer", usage))
    monkeypatch.setattr("src.harness.h0.llm_with_usage", mock_llm)

    result = H0SingleCall().answer(
        "What is a neuron?", run_id="test-h0", reply_type="answer"
    )

    assert result["answer"] == "brief answer"
    assert result["cited_pages"] == []
    assert result["retrieved"] == []
    assert result["steps"] == 1
    assert result["tokens"] == 15

    mock_llm.assert_called_once()
    messages, = mock_llm.call_args.args
    assert messages[0]["role"] == "system"
    assert "AI4015" in messages[0]["content"]
    assert messages[1] == {"role": "user", "content": "What is a neuron?"}
    assert mock_llm.call_args.kwargs["run_id"] == "test-h0"


def test_h1_retrieve_then_answer_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    chunks = [
        {
            "chunk_id": "a",
            "pdf": "LoRA_addendum.pdf",
            "page": 4,
            "score": 0.9,
            "text": "LoRA uses low-rank updates.",
        },
        {
            "chunk_id": "b",
            "pdf": "topic10_memory.pdf",
            "page": 5,
            "score": 0.8,
            "text": "Memory networks store facts.",
        },
        {
            "chunk_id": "c",
            "pdf": "other.pdf",
            "page": 1,
            "score": 0.7,
            "text": "Unused chunk.",
        },
        {
            "chunk_id": "d",
            "pdf": "other.pdf",
            "page": 2,
            "score": 0.6,
            "text": "Also unused.",
        },
    ]
    mock_search = MagicMock(return_value=chunks)
    monkeypatch.setattr("src.harness.h1.search_notes", mock_search)

    reply = (
        "LoRA adapts with low-rank matrices.\n"
        "Sources: LoRA_addendum.pdf p4"
    )
    usage = {"prompt_tokens": 40, "completion_tokens": 12, "total_tokens": 52}
    mock_llm = MagicMock(return_value=(reply, usage))
    monkeypatch.setattr("src.harness.h1.llm_with_usage", mock_llm)

    result = H1RetrieveThenAnswer().answer(
        "What is LoRA?", run_id="test-h1", reply_type="answer"
    )

    mock_search.assert_called_once_with("What is LoRA?", k=4)
    mock_llm.assert_called_once()
    messages, = mock_llm.call_args.args
    user = messages[1]["content"]
    assert "[LoRA_addendum.pdf p4]" in user
    assert "[topic10_memory.pdf p5]" in user
    assert "LoRA uses low-rank updates." in user
    assert "Question: What is LoRA?" in user
    assert mock_llm.call_args.kwargs["run_id"] == "test-h1"

    assert result["answer"] == reply
    assert result["cited_pages"] == [{"pdf": "LoRA_addendum.pdf", "page": 4}]
    assert result["retrieved"] == [
        {"pdf": "LoRA_addendum.pdf", "page": 4},
        {"pdf": "topic10_memory.pdf", "page": 5},
        {"pdf": "other.pdf", "page": 1},
        {"pdf": "other.pdf", "page": 2},
    ]
    assert result["steps"] == 1
    assert result["tokens"] == 52
