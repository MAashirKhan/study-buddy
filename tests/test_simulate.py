"""Tests for day simulator (mocked LLM + search)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from src.simulate import parse_topics, run_student
from src.tools import quiz as quiz_mod

TOPICS = [
    "BPE tokenization",
    "Decoder-only transformers",
    "Pretraining",
    "LoRA and PEFT",
    "Contrastive learning",
    "MoE and quantization",
    "Reasoning models",
    "Agent memory",
    "Harness engineering",
]


def test_parse_topics_valid() -> None:
    text = "Topics: LoRA and PEFT; Agent memory; BPE tokenization"
    assert parse_topics(text, TOPICS, 3) == [
        "LoRA and PEFT",
        "Agent memory",
        "BPE tokenization",
    ]


def test_parse_topics_case_insensitive() -> None:
    text = "topics: lora and peft; AGENT MEMORY"
    assert parse_topics(text, TOPICS, 2) == ["LoRA and PEFT", "Agent memory"]


def test_parse_topics_wrong_count() -> None:
    text = "Topics: LoRA and PEFT; Agent memory"
    assert parse_topics(text, TOPICS, 3) is None


def test_parse_topics_unknown_topic() -> None:
    text = "Topics: LoRA and PEFT; Not a topic; BPE tokenization"
    assert parse_topics(text, TOPICS, 3) is None


def test_parse_topics_extra_text() -> None:
    text = (
        "Sure, here is today's plan.\n"
        "Topics: Pretraining; Reasoning models; Harness engineering\n"
        "Good luck!"
    )
    assert parse_topics(text, TOPICS, 3) == [
        "Pretraining",
        "Reasoning models",
        "Harness engineering",
    ]


REQUIRED_DAY_FIELDS = {
    "day",
    "student_id",
    "student_name",
    "topic_order",
    "round1_topics",
    "round2_topics",
    "weak_topics_at_start",
    "quiz_results",
    "content_results",
    "format_failures",
    "llm_calls",
    "tokens",
    "memory_size",
    "snapshot",
}


def _usage(n: int = 8) -> dict[str, int]:
    return {"prompt_tokens": n, "completion_tokens": 0, "total_tokens": n}


def _llm_side_effect(messages: list[dict[str, str]], run_id: str = "") -> tuple[str, dict]:
    user = ""
    for msg in reversed(messages):
        if msg.get("role") == "user":
            user = str(msg.get("content", ""))
            break
    lower = user.lower()
    if "choose exactly 3 topics" in lower:
        reply = "Topics: LoRA and PEFT; Agent memory; BPE tokenization"
    elif "choose exactly 2 topics" in lower:
        reply = "Topics: LoRA and PEFT; Agent memory"
    else:
        reply = "A short answer.\nSources: LoRA_addendum.pdf p4"
    return reply, _usage()


@pytest.fixture(autouse=True)
def _reset_quiz_bank() -> None:
    quiz_mod.reset()
    yield
    quiz_mod.reset()


def test_run_student_two_days_jsonl(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    mock_llm = MagicMock(side_effect=_llm_side_effect)
    monkeypatch.setattr("src.harness.h0.llm_with_usage", mock_llm)
    mock_search = MagicMock(return_value=[])
    monkeypatch.setattr("src.rag.search.search_notes", mock_search)
    monkeypatch.setattr("src.harness.h1.search_notes", mock_search)

    raw_dir = tmp_path / "raw"
    monkeypatch.setattr("src.simulate.RESULTS_RAW_DIR", raw_dir)

    record = {
        "id": "ali",
        "name": "Ali",
        "split": "dev",
        "weak": ["LoRA and PEFT", "Agent memory", "BPE tokenization"],
        "learn_rate": 0.4,
        "forget_rate": 0.1,
    }
    days = run_student("h0", record, days=2, seed=1)
    assert len(days) == 2

    out_path = raw_dir / "h0_ali_seed1.jsonl"
    assert out_path.is_file()
    lines = [ln for ln in out_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 2

    for i, line in enumerate(lines):
        row: dict[str, Any] = json.loads(line)
        assert REQUIRED_DAY_FIELDS <= set(row)
        assert row["day"] == i + 1
        assert row["student_id"] == "ali"
        assert row["student_name"] == "Ali"
        assert len(row["round1_topics"]) == 3
        assert len(row["round2_topics"]) == 2
        assert isinstance(row["topic_order"], list)
        assert len(row["topic_order"]) == len(TOPICS)
        assert set(row["topic_order"]) == set(TOPICS)
        assert isinstance(row["weak_topics_at_start"], list)
        assert isinstance(row["quiz_results"], list)
        assert len(row["content_results"]) == 2
        for cr in row["content_results"]:
            assert "answer" in cr
            assert "cited_pages" in cr
            assert "retrieved" in cr
            assert "gold_pdf" in cr
            assert "gold_page" in cr
        assert "weak" in row["snapshot"]
        assert row["memory_size"] == 0  # h0 has no long-term memory
        assert days[i]["day"] == row["day"]

    # Harness must never see correct_idx in any LLM prompt.
    for call in mock_llm.call_args_list:
        messages = call.args[0]
        blob = json.dumps(messages, ensure_ascii=False)
        assert "correct_idx" not in blob

    # Days use different seeded shuffles.
    assert days[0]["topic_order"] != days[1]["topic_order"]


def test_topic_order_identical_across_harnesses(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    mock_llm = MagicMock(side_effect=_llm_side_effect)
    monkeypatch.setattr("src.harness.h0.llm_with_usage", mock_llm)
    monkeypatch.setattr("src.harness.h1.llm_with_usage", mock_llm)
    mock_search = MagicMock(return_value=[])
    monkeypatch.setattr("src.rag.search.search_notes", mock_search)
    monkeypatch.setattr("src.harness.h1.search_notes", mock_search)
    monkeypatch.setattr("src.simulate.RESULTS_RAW_DIR", tmp_path / "raw")

    record = {
        "id": "ali",
        "name": "Ali",
        "split": "dev",
        "weak": ["LoRA and PEFT", "Agent memory", "BPE tokenization"],
        "learn_rate": 0.4,
        "forget_rate": 0.1,
    }
    days_h0 = run_student("h0", record, days=2, seed=1)
    days_h1 = run_student("h1", record, days=2, seed=1)

    assert days_h0[0]["topic_order"] == days_h1[0]["topic_order"]
    assert days_h0[1]["topic_order"] == days_h1[1]["topic_order"]
    assert days_h0[0]["topic_order"] != days_h0[1]["topic_order"]
    assert days_h1[0]["topic_order"] != days_h1[1]["topic_order"]
