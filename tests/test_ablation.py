"""End-to-end H5 ablation path (fake LLM; no real API calls)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from experiments import run_harness
from src.harness import get_harness
from src.harness.ablation import h5_flags_for_ablation, validate_harness_ablation
from src.harness.h5 import H5Verified
from src.memory import consolidate as consolidate_mod
from src.memory import store as store_mod
from src.simulate import make_run_id
from src.tools import registry


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db = tmp_path / "memory.sqlite"
    store_mod.set_db_path(db)
    store_mod.set_encoder(
        lambda text: np.array([1.0, 0.0, 0.0], dtype=np.float32)
    )
    monkeypatch.setattr(consolidate_mod, "TOPICS_PATH", Path("data/topics.json"))
    monkeypatch.setattr("src.trace.TRACES_DIR", tmp_path / "traces")
    try:
        yield tmp_path
    finally:
        store_mod.reset_module()
        store_mod.set_db_path(Path("data/memory.sqlite"))


def _usage(n: int = 5) -> dict[str, int]:
    return {"prompt_tokens": n, "completion_tokens": 0, "total_tokens": n}


def _final(text: str) -> tuple[str, dict[str, int]]:
    return (f"Thought: done\nFinal Answer: {text}", _usage())


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_h5_flags_for_ablation_mapping() -> None:
    assert h5_flags_for_ablation("base") == {
        "verification": True,
        "memory": True,
        "forgetting": True,
        "planner": True,
    }
    assert h5_flags_for_ablation("verification") == {
        "verification": False,
        "memory": True,
        "forgetting": True,
        "planner": True,
    }
    assert h5_flags_for_ablation("memory")["memory"] is False
    assert h5_flags_for_ablation("forgetting")["forgetting"] is False
    assert h5_flags_for_ablation("planner")["planner"] is False
    with pytest.raises(ValueError, match="Unknown ablation"):
        h5_flags_for_ablation("other")


def test_non_base_ablation_requires_h5() -> None:
    with pytest.raises(ValueError, match="only valid with --harness h5"):
        validate_harness_ablation("h4", "memory")
    with pytest.raises(ValueError, match="only valid with --harness h5"):
        get_harness("h0", ablation="planner")
    # base is fine on any harness
    assert get_harness("h0", ablation="base").name == "h0"


def test_run_id_contains_ablation_name() -> None:
    assert make_run_id("h5", "ali", 1, ablation="memory") == "h5_memory_ali_seed1"
    assert make_run_id("h5", "ali", 1, ablation="verification") == (
        "h5_verification_ali_seed1"
    )
    assert make_run_id("h5", "sara", 2, ablation="base") == "h5_base_sara_seed2"


@pytest.mark.parametrize(
    "ablation,off_flag",
    [
        ("verification", "verification"),
        ("memory", "memory"),
        ("forgetting", "forgetting"),
        ("planner", "planner"),
    ],
)
def test_each_ablation_builds_h5_with_exactly_one_flag_false(
    ablation: str,
    off_flag: str,
) -> None:
    h = get_harness("h5", ablation=ablation)
    assert isinstance(h, H5Verified)
    flags = {
        "verification": h.verification,
        "memory": h.memory,
        "forgetting": h.forgetting,
        "planner": h.planner,
    }
    assert flags[off_flag] is False
    assert sum(1 for v in flags.values() if v is False) == 1


def test_base_ablation_all_flags_true() -> None:
    h = get_harness("h5", ablation="base")
    assert isinstance(h, H5Verified)
    assert h.verification and h.memory and h.forgetting and h.planner
    assert "plan_review" in h.tools


def test_memory_ablation_no_recall_or_consolidate_traces(
    monkeypatch: pytest.MonkeyPatch,
    _isolated: Path,
) -> None:
    traces_dir = _isolated / "traces"
    monkeypatch.setitem(
        registry.TOOLS["search_notes"],
        "fn",
        MagicMock(return_value=[]),
    )
    # Valid Topics line so verification (still on) does not retry.
    monkeypatch.setattr(
        "src.harness.h5.llm_with_usage",
        MagicMock(
            side_effect=[
                _final(
                    "Topics: LoRA and PEFT; Agent memory; BPE tokenization"
                )
            ]
        ),
    )
    # Seed a memory so a true recall would find something if called.
    store_mod.save(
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
            "outcome": "wrong",
        }
    )

    run_id = "h5_memory_ali_seed1"
    h = get_harness("h5", ablation="memory")
    assert h.memory is False
    h.start_session("ali", "Ali", day=2, run_id=run_id)
    h.answer("Plan topics.", run_id=run_id, reply_type="plan")
    h.end_session()

    rows = _read_jsonl(traces_dir / f"{run_id}.jsonl")
    kinds = [r["kind"] for r in rows]
    assert "recall" not in kinds
    assert "memory" not in kinds  # consolidate logs kind=memory


def test_planner_ablation_no_plan_review_tool() -> None:
    h = get_harness("h5", ablation="planner")
    assert h.planner is False
    assert "plan_review" not in h.tools


def test_verification_ablation_no_check_lines(
    monkeypatch: pytest.MonkeyPatch,
    _isolated: Path,
) -> None:
    traces_dir = _isolated / "traces"
    monkeypatch.setitem(
        registry.TOOLS["search_notes"],
        "fn",
        MagicMock(return_value=[]),
    )
    # Bad topics line would normally trigger check + retry if verification on.
    monkeypatch.setattr(
        "src.harness.h5.llm_with_usage",
        MagicMock(side_effect=[_final("Topics: Not A Real Topic")]),
    )

    run_id = "h5_verification_ali_seed1"
    h = get_harness("h5", ablation="verification")
    assert h.verification is False
    h.answer("Plan 3 topics.", run_id=run_id, reply_type="plan")

    rows = _read_jsonl(traces_dir / f"{run_id}.jsonl")
    assert not any(r["kind"] == "check" for r in rows)


def test_run_harness_rejects_ablation_on_non_h5(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(run_harness, "load_students", lambda _s: [])
    rc = run_harness.main(
        [
            "--harness",
            "h4",
            "--students",
            "dev",
            "--ablation",
            "memory",
        ]
    )
    assert rc == 2
    err = capsys.readouterr().err
    assert "only valid with --harness h5" in err


def test_run_harness_days_default_is_seven(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(run_harness, "RESULTS_RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(
        run_harness,
        "load_students",
        lambda _s: [
            {
                "id": "ali",
                "name": "Ali",
                "split": "dev",
                "weak": ["LoRA and PEFT"],
                "learn_rate": 0.4,
                "forget_rate": 0.1,
            }
        ],
    )
    captured: dict[str, Any] = {}

    def fake_run_student(*_a: Any, **kwargs: Any) -> list[dict]:
        captured["days"] = kwargs.get("days")
        return [
            {
                "day": 1,
                "snapshot": {"weak": []},
                "quiz_results": [],
                "format_failures": 0,
                "tokens": 0,
            }
        ]

    monkeypatch.setattr(run_harness, "run_student", fake_run_student)
    rc = run_harness.main(["--harness", "h5", "--students", "dev", "--force"])
    assert rc == 0
    assert captured["days"] == 7


def test_metrics_n_days_from_raw_file_length() -> None:
    from src.metrics import compute_run_metrics

    run_id = "h5_memory_ali_seed1"
    days = [
        {
            "day": i,
            "host": "t",
            "round1_topics": ["A"],
            "weak_topics_at_start": [],
            "quiz_results": [],
            "content_results": [],
            "format_failures": 0,
            "llm_calls": 0,
            "memory_size": 0,
            "snapshot": {"weak": []},
        }
        for i in range(1, 4)
    ]
    row = compute_run_metrics(run_id, days, [])
    assert row["n_days"] == 3
    assert row["ablation"] == "memory"
