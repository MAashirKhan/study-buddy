"""Per-harness tool sets and test I/O isolation."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src import llm
from src import trace
from src.harness.h2 import H2ToolLoop
from src.harness.h3 import H3PlannerExecutor
from src.harness.h4 import H4ToolLoopMemory
from src.harness.h5 import H5Verified
from src.tools.registry import TOOLS


def _usage(n: int = 3) -> dict[str, int]:
    return {"prompt_tokens": n, "completion_tokens": 0, "total_tokens": n}


def test_plan_review_stays_on_h5_after_h3_and_h4(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Constructing H3/H4 must not strip plan_review from an existing H5."""
    h5 = H5Verified()
    h3 = H3PlannerExecutor()
    h4 = H4ToolLoopMemory(planner=False)

    assert "plan_review" in h5.tools
    assert "plan_review" not in h3.tools
    assert "plan_review" not in h4.tools
    assert "plan_review" not in TOOLS

    # H5 can still call plan_review after the others were built.
    mock_plan = MagicMock(
        return_value=[{"topic": "LoRA and PEFT", "reason": "weak_due", "score": 35}]
    )
    h5.tools["plan_review"]["fn"] = mock_plan

    replies = [
        (
            "Thought: use planner\n"
            "Action: plan_review\n"
            'Action Input: {"n": 3}',
            _usage(4),
        ),
        (
            "Thought: done\n"
            "Final Answer: Topics: LoRA and PEFT; Agent memory; BPE tokenization\n"
            "Sources: Not found in the notes.",
            _usage(5),
        ),
    ]
    monkeypatch.setattr(
        "src.harness.h5.llm_with_usage",
        MagicMock(side_effect=replies),
    )

    result = h5.answer("Plan 3 topics.", run_id="test-h5-after-h3", reply_type="plan")
    mock_plan.assert_called_once_with(n=3)
    assert "LoRA and PEFT" in result["answer"]


def test_harness_trace_does_not_touch_real_traces_dir(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Harness unit tests must write under tmp, not traces/{run_id}.jsonl."""
    run_id = "test-isolation-probe"
    real_path = Path("traces") / f"{run_id}.jsonl"
    before = real_path.read_bytes() if real_path.exists() else None
    before_mtime = real_path.stat().st_mtime_ns if real_path.exists() else None

    assert Path(trace.TRACES_DIR) != Path("traces")
    assert Path(llm.CACHE_PATH) != Path("data/cache.sqlite")

    monkeypatch.setattr(
        "src.harness.h2.llm_with_usage",
        MagicMock(
            return_value=(
                "Thought: done\n"
                "Final Answer: hello\n"
                "Sources: notes.pdf p1",
                _usage(2),
            )
        ),
    )
    H2ToolLoop().answer("q?", run_id=run_id, reply_type="answer")

    tmp_file = Path(trace.TRACES_DIR) / f"{run_id}.jsonl"
    assert tmp_file.is_file()
    assert tmp_file.read_text(encoding="utf-8").strip()

    if before is None:
        assert not real_path.exists()
    else:
        assert real_path.read_bytes() == before
        assert real_path.stat().st_mtime_ns == before_mtime
