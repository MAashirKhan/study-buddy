"""Unit tests for memory forgetting (merge, overwrite, decay)."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.harness.h4 import H4ToolLoopMemory
from src.memory import consolidate as consolidate_mod
from src.memory import store as store_mod
from src.memory.forget import forget
from src.memory.store import all_records, reset, save


@pytest.fixture(autouse=True)
def _isolated_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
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


def _save(
    *,
    text: str,
    importance: float,
    created_day: int,
    last_used_day: int | None = None,
    topic: str = "LoRA and PEFT",
    mtype: str = "episodic",
    count: int = 0,
    outcome: str = "neutral",
    vec: np.ndarray | None = None,
    student_id: str = "ali",
) -> dict[str, Any]:
    return save(
        {
            "student_id": student_id,
            "type": mtype,
            "topic": topic,
            "text": text,
            "importance": importance,
            "created_day": created_day,
            "last_used_day": (
                last_used_day if last_used_day is not None else created_day
            ),
            "count": count,
            "outcome": outcome,
            "vec": vec if vec is not None else np.array([1.0, 0.0, 0.0], dtype=np.float32),
        }
    )


def test_near_duplicates_merge_sum_count_max_importance() -> None:
    vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    a = _save(
        text="Day 1: answered LoRA and PEFT wrong",
        importance=6,
        created_day=1,
        count=2,
        outcome="wrong",
        vec=vec,
    )
    b = _save(
        text="Day 2: answered LoRA and PEFT wrong",
        importance=8,
        created_day=2,
        count=3,
        outcome="wrong",
        vec=vec.copy(),
    )
    out = forget("ali", today=3, session_results=[])
    assert out["merged"] == 1
    stored = all_records("ali")
    assert len(stored) == 1
    assert stored[0]["count"] == 5
    assert stored[0]["importance"] == 8.0
    # Newest text kept (day 2), tie-break not needed.
    assert stored[0]["text"] == b["text"]
    assert stored[0]["id"] in {a["id"], b["id"]}
    assert out["size_after"] == 1


def test_llm_rule_same_day_merges_below_merge_sim() -> None:
    rule = _save(
        text="Day 1: answered LoRA and PEFT wrong",
        importance=7,
        created_day=1,
        count=1,
        outcome="wrong",
        vec=np.array([1.0, 0.0, 0.0], dtype=np.float32),
    )
    llm = _save(
        text="User failed a quiz on LoRA and PEFT about rank.",
        importance=5,
        created_day=1,
        count=1,
        outcome="wrong",
        vec=np.array([0.0, 1.0, 0.0], dtype=np.float32),
    )
    out = forget("ali", today=1, session_results=[])
    assert out["merged"] == 1
    stored = all_records("ali")
    assert len(stored) == 1
    assert stored[0]["count"] == 2
    assert stored[0]["importance"] == 7.0
    assert stored[0]["outcome"] == "wrong"
    assert stored[0]["text"] == llm["text"]
    assert stored[0]["id"] in {rule["id"], llm["id"]}


def test_same_day_llm_rule_kept_text_independent_of_insert_order() -> None:
    rule_text = "Day 1: answered LoRA and PEFT wrong"
    llm_text = "User failed a quiz on LoRA and PEFT about the 4x4 weight matrix W."

    def merge_in_order(first_text: str, second_text: str) -> str:
        reset("ali")
        for text in (first_text, second_text):
            is_rule = text == rule_text
            _save(
                text=text,
                importance=7 if is_rule else 5,
                created_day=1,
                count=1,
                outcome="wrong",
                vec=np.array(
                    [1.0, 0.0, 0.0] if is_rule else [0.0, 1.0, 0.0],
                    dtype=np.float32,
                ),
            )
        out = forget("ali", today=1, session_results=[])
        assert out["merged"] == 1
        stored = all_records("ali")
        assert len(stored) == 1
        assert stored[0]["outcome"] == "wrong"
        return str(stored[0]["text"])

    text_rule_first = merge_in_order(rule_text, llm_text)
    text_llm_first = merge_in_order(llm_text, rule_text)
    assert text_rule_first == llm_text
    assert text_llm_first == llm_text
    assert text_rule_first == text_llm_first


def test_overwrite_after_two_correct_sessions() -> None:
    _save(
        text="Day 1: answered LoRA and PEFT wrong",
        importance=7,
        created_day=1,
        topic="LoRA and PEFT",
        outcome="wrong",
    )
    _save(
        text="Student is weak on LoRA and PEFT",
        importance=6,
        created_day=1,
        topic="LoRA and PEFT",
        mtype="semantic",
        outcome="wrong",
        vec=np.array([0.0, 1.0, 0.0], dtype=np.float32),
    )
    topic = "LoRA and PEFT"
    forget("ali", today=2, session_results=[{"topic": topic, "correct": True}])
    assert len(all_records("ali")) == 2  # not overwritten yet

    out = forget("ali", today=3, session_results=[{"topic": topic, "correct": True}])
    assert out["overwritten"] >= 1
    stored = all_records("ali")
    texts = [r["text"] for r in stored]
    assert any("now answers LoRA and PEFT correctly" in t for t in texts)
    assert not any("answered LoRA and PEFT wrong" in t for t in texts)
    assert not any(t == "Student is weak on LoRA and PEFT" for t in texts)
    assert all(r["outcome"] != "wrong" for r in stored)


def test_one_correct_session_does_not_overwrite() -> None:
    _save(
        text="Day 1: answered LoRA and PEFT wrong",
        importance=7,
        created_day=1,
        outcome="wrong",
    )
    topic = "LoRA and PEFT"
    forget("ali", today=2, session_results=[{"topic": topic, "correct": True}])
    stored = all_records("ali")
    assert len(stored) == 1
    assert "answered LoRA and PEFT wrong" in stored[0]["text"]
    assert not any("now answers" in r["text"] for r in stored)


def test_mixed_wrong_and_right_resets_counter() -> None:
    _save(
        text="Day 1: answered LoRA and PEFT wrong",
        importance=7,
        created_day=1,
        outcome="wrong",
    )
    topic = "LoRA and PEFT"
    forget("ali", today=2, session_results=[{"topic": topic, "correct": True}])
    # Mixed session resets streak to 0.
    forget(
        "ali",
        today=3,
        session_results=[
            {"topic": topic, "correct": False},
            {"topic": topic, "correct": True},
        ],
    )
    # One more correct → streak=1, still no overwrite.
    forget("ali", today=4, session_results=[{"topic": topic, "correct": True}])
    stored = all_records("ali")
    assert any("answered LoRA and PEFT wrong" in r["text"] for r in stored)
    assert not any("now answers" in r["text"] for r in stored)


def test_decay_importance_and_min_age() -> None:
    today = 10
    _save(
        text="old mild weak note",
        importance=3,
        created_day=1,
        last_used_day=5,
        vec=np.array([1.0, 0.0, 0.0], dtype=np.float32),
    )
    _save(
        text="old critical weak note",
        importance=8,
        created_day=1,
        last_used_day=5,
        vec=np.array([0.0, 1.0, 0.0], dtype=np.float32),
    )
    _save(
        text="recent mild weak note",
        importance=3,
        created_day=8,
        last_used_day=8,
        vec=np.array([0.0, 0.0, 1.0], dtype=np.float32),
    )
    out = forget("ali", today=today, session_results=[])
    assert out["decayed"] == 1
    texts = {r["text"] for r in all_records("ali")}
    assert "old mild weak note" not in texts
    assert "old critical weak note" in texts
    assert "recent mild weak note" in texts


def test_forgetting_false_leaves_store_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _save(
        text="Day 1: answered LoRA and PEFT wrong",
        importance=7,
        created_day=1,
        outcome="wrong",
    )
    monkeypatch.setattr(consolidate_mod, "llm", MagicMock(return_value="[]"))

    h = H4ToolLoopMemory(forgetting=False)
    h.start_session("ali", "Ali", day=2)
    # Recall may bump last_used_day; forgetting=False must not change store further.
    before = sorted(all_records("ali"), key=lambda r: r["id"])
    h.end_session()
    after = sorted(all_records("ali"), key=lambda r: r["id"])

    assert len(after) == len(before) == 1
    for a, b in zip(after, before, strict=True):
        assert a["id"] == b["id"]
        assert a["text"] == b["text"]
        assert a["count"] == b["count"]
        assert a["importance"] == b["importance"]
        assert a["last_used_day"] == b["last_used_day"]
        assert a["created_day"] == b["created_day"]


def test_size_after_matches_record_count() -> None:
    vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    _save(
        text="Day 1: answered LoRA and PEFT wrong",
        importance=7,
        created_day=1,
        outcome="wrong",
        vec=vec,
    )
    _save(
        text="Day 1: answered LoRA and PEFT wrong again",
        importance=7,
        created_day=1,
        outcome="wrong",
        vec=vec.copy(),
    )
    out = forget("ali", today=2, session_results=[])
    assert out["size_after"] == len(all_records("ali"))


def test_llm_style_failed_quiz_overwritten_by_outcome() -> None:
    topic = "LoRA and PEFT"
    _save(
        text=f"User failed a quiz on {topic}",
        importance=7,
        created_day=1,
        topic=topic,
        outcome="wrong",
        vec=np.array([1.0, 0.0, 0.0], dtype=np.float32),
    )
    forget("ali", today=2, session_results=[{"topic": topic, "correct": True}])
    assert len(all_records("ali")) == 1
    assert all_records("ali")[0]["outcome"] == "wrong"

    forget("ali", today=3, session_results=[{"topic": topic, "correct": True}])
    stored = all_records("ali")
    assert len(stored) == 1
    assert "now answers LoRA and PEFT correctly" in stored[0]["text"]
    assert stored[0]["outcome"] == "correct"
    assert not any("User failed a quiz" in r["text"] for r in stored)


def test_merge_keeps_wrong_outcome_from_older_rule() -> None:
    rule = _save(
        text="Day 1: answered LoRA and PEFT wrong",
        importance=7,
        created_day=1,
        count=1,
        outcome="wrong",
        vec=np.array([1.0, 0.0, 0.0], dtype=np.float32),
    )
    llm = _save(
        text="User failed a quiz on LoRA and PEFT about rank.",
        importance=5,
        created_day=2,
        count=1,
        outcome="neutral",
        vec=np.array([1.0, 0.0, 0.0], dtype=np.float32),
    )
    out = forget("ali", today=3, session_results=[])
    assert out["merged"] == 1
    stored = all_records("ali")
    assert len(stored) == 1
    assert stored[0]["text"] == llm["text"]  # newer text kept
    assert stored[0]["outcome"] == "wrong"  # wrong wins
    assert stored[0]["id"] in {rule["id"], llm["id"]}


def test_migration_old_db_backfills_outcome(tmp_path: Path) -> None:
    db = tmp_path / "legacy_memory.sqlite"
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE memories ("
        "  id TEXT PRIMARY KEY,"
        "  student_id TEXT NOT NULL,"
        "  type TEXT NOT NULL,"
        "  topic TEXT NOT NULL,"
        "  text TEXT NOT NULL,"
        "  importance REAL NOT NULL,"
        "  created_day INTEGER NOT NULL,"
        "  last_used_day INTEGER NOT NULL,"
        "  count INTEGER NOT NULL,"
        "  vec BLOB NOT NULL"
        ")"
    )
    vec = np.array([1.0, 0.0, 0.0], dtype=np.float32).tobytes()
    conn.execute(
        "INSERT INTO memories ("
        "  id, student_id, type, topic, text, importance,"
        "  created_day, last_used_day, count, vec"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "legacy-1",
            "ali",
            "episodic",
            "LoRA and PEFT",
            "Day 1: answered LoRA and PEFT wrong",
            7.0,
            1,
            1,
            0,
            vec,
        ),
    )
    conn.execute(
        "INSERT INTO memories ("
        "  id, student_id, type, topic, text, importance,"
        "  created_day, last_used_day, count, vec"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "legacy-2",
            "ali",
            "semantic",
            "Pretraining",
            "Day 2: now answers Pretraining correctly (was weak before)",
            5.0,
            2,
            2,
            0,
            vec,
        ),
    )
    conn.execute(
        "INSERT INTO memories ("
        "  id, student_id, type, topic, text, importance,"
        "  created_day, last_used_day, count, vec"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "legacy-3",
            "ali",
            "semantic",
            "Agent memory",
            "Notes preference: short explanations",
            3.0,
            1,
            1,
            0,
            vec,
        ),
    )
    conn.commit()
    conn.close()

    store_mod.set_db_path(db)
    store_mod.set_encoder(
        lambda text: np.array([1.0, 0.0, 0.0], dtype=np.float32)
    )
    by_id = {r["id"]: r for r in all_records("ali")}
    assert "outcome" in by_id["legacy-1"]
    assert by_id["legacy-1"]["outcome"] == "wrong"
    assert by_id["legacy-2"]["outcome"] == "correct"
    assert by_id["legacy-3"]["outcome"] == "neutral"
