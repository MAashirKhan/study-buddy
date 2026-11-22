"""Tests for experiments.inspect_run (fixture files only)."""

from __future__ import annotations

import json
from pathlib import Path

from experiments.inspect_run import inspect_run


def test_inspect_run_prints_day_fields(
    tmp_path: Path,
    capsys,
) -> None:
    raw = tmp_path / "raw"
    traces = tmp_path / "traces"
    raw.mkdir()
    traces.mkdir()
    run_id = "h5_base_ali_seed1"

    day = {
        "day": 2,
        "student_id": "ali",
        "weak_topics_at_start": ["LoRA and PEFT"],
        "round1_topics": ["LoRA and PEFT", "Agent memory", "BPE tokenization"],
        "round2_topics": ["LoRA and PEFT", "Agent memory"],
        "quiz_results": [{"topic": "LoRA and PEFT", "qid": "x", "correct": False}],
        "format_failures": 0,
        "memory_size": 2,
        "content_results": [],
        "snapshot": {"weak": ["LoRA and PEFT"]},
    }
    (raw / f"{run_id}.jsonl").write_text(
        json.dumps(day, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (traces / f"{run_id}.jsonl").write_text(
        json.dumps(
            {
                "kind": "recall",
                "run_id": run_id,
                "step": "recall",
                "data": {
                    "topics": ["LoRA and PEFT"],
                    "n": 4,
                    "day": 2,
                    "student_id": "ali",
                },
            },
            ensure_ascii=False,
        )
        + "\n"
        + json.dumps(
            {
                "kind": "check",
                "run_id": run_id,
                "step": "check",
                "data": {
                    "reply_type": "plan",
                    "first_label": "bad_topics_line",
                    "final_label": None,
                    "retried": True,
                    "fallback": False,
                },
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (traces / "plan_ali.jsonl").write_text(
        json.dumps(
            {
                "kind": "plan_review",
                "run_id": "plan_ali",
                "step": "plan_review",
                "data": {
                    "student_id": "ali",
                    "day": 2,
                    "n": 3,
                    "topics": [{"topic": "LoRA and PEFT", "reason": "weak_due"}],
                },
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    rc = inspect_run(run_id, raw_dir=raw, traces_dir=traces)
    assert rc == 0
    out = capsys.readouterr().out
    assert "weak_topics_at_start: ['LoRA and PEFT']" in out
    assert "round1_topics:" in out
    assert "recalled topics:      ['LoRA and PEFT']" in out
    assert "plan_review:" in out
    assert "LoRA and PEFT" in out
    assert "first_label='bad_topics_line'" in out
    assert "fallback=False" in out
