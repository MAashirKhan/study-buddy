"""Unit tests for long-term memory store, consolidate, and H4."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.harness import get_harness
from src.harness.h4 import H4ToolLoopMemory
from src.memory import consolidate as consolidate_mod
from src.memory import store as store_mod
from src.memory.consolidate import consolidate
from src.memory.store import all_records, recall, reset, save, score
from src.tools import registry


@pytest.fixture(autouse=True)
def _isolated_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Each test gets its own DB and a fake encoder (no MiniLM download)."""
    db = tmp_path / "memory.sqlite"
    store_mod.set_db_path(db)
    store_mod.set_encoder(
        lambda text: np.array(
            [float(len(text) % 7), 1.0, 0.0],
            dtype=np.float32,
        )
    )
    monkeypatch.setattr(consolidate_mod, "TOPICS_PATH", Path("data/topics.json"))
    traces = tmp_path / "traces"
    monkeypatch.setattr("src.trace.TRACES_DIR", traces)
    try:
        yield
    finally:
        store_mod.reset_module()
        store_mod.set_db_path(Path("data/memory.sqlite"))


def _rec(
    *,
    student_id: str = "ali",
    text: str,
    importance: float,
    last_used_day: int,
    vec: np.ndarray,
    topic: str = "LoRA and PEFT",
    mtype: str = "episodic",
    created_day: int | None = None,
) -> dict[str, Any]:
    day0 = created_day if created_day is not None else last_used_day
    return save(
        {
            "student_id": student_id,
            "type": mtype,
            "topic": topic,
            "text": text,
            "importance": importance,
            "created_day": day0,
            "last_used_day": last_used_day,
            "count": 0,
            "vec": vec,
        }
    )


def test_score_relevance_changes_order() -> None:
    q = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    low = _rec(
        text="low-rel",
        importance=5,
        last_used_day=10,
        vec=np.array([0.0, 1.0, 0.0], dtype=np.float32),
    )
    high = _rec(
        text="high-rel",
        importance=5,
        last_used_day=10,
        vec=np.array([1.0, 0.0, 0.0], dtype=np.float32),
    )
    assert score(high, q, today=10) > score(low, q, today=10)


def test_score_recency_changes_order() -> None:
    q = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    old = _rec(text="old", importance=5, last_used_day=1, vec=vec)
    recent = _rec(text="recent", importance=5, last_used_day=10, vec=vec.copy())
    assert score(recent, q, today=10) > score(old, q, today=10)


def test_score_importance_changes_order() -> None:
    q = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    mild = _rec(text="mild", importance=1, last_used_day=10, vec=vec)
    critical = _rec(text="critical", importance=10, last_used_day=10, vec=vec.copy())
    assert score(critical, q, today=10) > score(mild, q, today=10)


def test_recall_updates_last_used_day() -> None:
    vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    rec = _rec(text="mistake on LoRA", importance=7, last_used_day=1, vec=vec)
    assert rec["last_used_day"] == 1

    # Encoder ignores text; force query vec via injected encoder matching `vec`.
    store_mod.set_encoder(lambda _t: np.array([1.0, 0.0, 0.0], dtype=np.float32))
    top = recall("ali", "weak topics", today=5, k=1)
    assert len(top) == 1
    assert top[0]["id"] == rec["id"]
    assert top[0]["last_used_day"] == 5

    stored = all_records("ali")
    assert len(stored) == 1
    assert stored[0]["last_used_day"] == 5


def test_consolidate_drops_invalid_keeps_wrong_answers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bad_json = (
        "<think>scratch</think>\n"
        "```json\n"
        "["
        '{"type": "episodic", "topic": "LoRA and PEFT",'
        ' "text": "weak on LoRA", "importance": 8},'
        '{"type": "bogus", "topic": "LoRA and PEFT",'
        ' "text": "bad type", "importance": 5},'
        '{"type": "semantic", "topic": "not-a-topic",'
        ' "text": "bad topic", "importance": 5},'
        '{"type": "semantic", "topic": "Pretraining",'
        ' "text": "", "importance": 5},'
        '{"type": "semantic", "topic": "Pretraining",'
        ' "text": "strong at pretraining", "importance": 99}'
        "]"
        "\n```"
    )
    mock_llm = MagicMock(return_value=bad_json)
    monkeypatch.setattr(consolidate_mod, "llm", mock_llm)

    messages = [
        {
            "role": "user",
            "content": (
                "Quiz result: topic=LoRA and PEFT, correct=False. "
                "Explanation: rank is wrong."
            ),
        },
        {
            "role": "user",
            "content": (
                "Quiz result: topic=BPE tokenization, correct=True. "
                "Explanation: ok."
            ),
        },
    ]
    saved = consolidate("ali", messages, today=3)
    mock_llm.assert_called_once()

    texts = {r["text"] for r in saved}
    assert "Day 3: answered LoRA and PEFT wrong" in texts
    assert "weak on LoRA" in texts
    # Invalid LLM items must not appear.
    assert "bad type" not in texts
    assert "bad topic" not in texts
    assert "strong at pretraining" not in texts
    assert not any("BPE" in t and "wrong" in t for t in texts)

    by_text = {r["text"]: r for r in saved}
    assert by_text["Day 3: answered LoRA and PEFT wrong"]["outcome"] == "wrong"
    assert by_text["weak on LoRA"]["outcome"] == "wrong"

    stored = all_records("ali")
    assert len(stored) == 2


def test_get_harness_h4() -> None:
    assert isinstance(get_harness("h4"), H4ToolLoopMemory)


def _usage(n: int = 10) -> dict[str, int]:
    return {"prompt_tokens": n, "completion_tokens": 0, "total_tokens": n}


def test_h4_puts_recalled_memories_in_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store_mod.set_encoder(lambda _t: np.array([1.0, 0.0, 0.0], dtype=np.float32))
    save(
        {
            "student_id": "ali",
            "type": "episodic",
            "topic": "LoRA and PEFT",
            "text": "Day 1: answered LoRA and PEFT wrong",
            "importance": 7,
            "created_day": 1,
            "last_used_day": 1,
            "count": 0,
            "vec": np.array([1.0, 0.0, 0.0], dtype=np.float32),
        }
    )

    monkeypatch.setitem(
        registry.TOOLS["search_notes"],
        "fn",
        MagicMock(return_value=[]),
    )

    snapshots: list[list[dict]] = []

    def fake_llm(messages: list, run_id: str = "default"):
        snapshots.append(list(messages))
        return (
            "Thought: done\n"
            "Final Answer: Topics: LoRA and PEFT; Agent memory; BPE tokenization\n"
            "Sources: Not found in the notes.",
            _usage(5),
        )

    monkeypatch.setattr("src.harness.h2.llm_with_usage", fake_llm)
    monkeypatch.setattr(
        "src.memory.consolidate.llm",
        MagicMock(return_value="[]"),
    )

    h = H4ToolLoopMemory()
    h.start_session("ali", "Ali", day=2)
    result = h.answer("Plan 3 topics.", run_id="test-h4-mem", reply_type="plan")
    h.end_session()

    assert result["steps"] == 1
    assert len(snapshots) == 1
    system = snapshots[0][0]["content"]
    assert "Known about this student (from earlier sessions):" in system
    assert "Day 1: answered LoRA and PEFT wrong" in system
