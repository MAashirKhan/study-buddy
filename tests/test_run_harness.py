"""Resume behaviour for experiments.run_harness."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from experiments import run_harness
from src.simulate import make_run_id


def _day_line(day: int, student_id: str = "ali") -> dict[str, Any]:
    return {
        "day": day,
        "student_id": student_id,
        "student_name": student_id.title(),
        "snapshot": {"weak": []},
        "quiz_results": [],
        "format_failures": 0,
        "tokens": 0,
    }


def _write_raw(raw_dir: Path, run_id: str, n_days: int, student_id: str) -> None:
    path = raw_dir / f"{run_id}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for day in range(1, n_days + 1):
            fh.write(json.dumps(_day_line(day, student_id), ensure_ascii=False) + "\n")


def test_resume_skips_complete_reruns_partial(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw_dir = tmp_path / "raw"
    monkeypatch.setattr(run_harness, "RESULTS_RAW_DIR", raw_dir)

    days_n = 3
    seed = 1
    ablation = "base"
    harness = "h0"

    complete_id = "ali"
    partial_id = "sara"
    complete_run = make_run_id(harness, complete_id, seed, ablation=ablation)
    partial_run = make_run_id(harness, partial_id, seed, ablation=ablation)

    _write_raw(raw_dir, complete_run, days_n, complete_id)
    _write_raw(raw_dir, partial_run, 1, partial_id)  # incomplete: 1 of 3

    records = [
        {
            "id": complete_id,
            "name": "Ali",
            "split": "dev",
            "weak": ["LoRA and PEFT"],
            "learn_rate": 0.4,
            "forget_rate": 0.1,
        },
        {
            "id": partial_id,
            "name": "Sara",
            "split": "dev",
            "weak": ["Pretraining"],
            "learn_rate": 0.5,
            "forget_rate": 0.1,
        },
    ]
    monkeypatch.setattr(run_harness, "load_students", lambda _split: records)

    called: list[str] = []

    def fake_run_student(
        harness_name: str,
        student_record: dict[str, Any],
        days: int = 7,
        seed: int = 1,
        ablation: str = "base",
    ) -> list[dict]:
        called.append(str(student_record["id"]))
        # Pretend a full fresh run from day 1.
        out = [
            {
                "day": d,
                "snapshot": {"weak": []},
                "quiz_results": [],
                "format_failures": 0,
                "tokens": 0,
            }
            for d in range(1, days + 1)
        ]
        return out

    monkeypatch.setattr(run_harness, "run_student", fake_run_student)

    rc = run_harness.main(
        [
            "--harness",
            harness,
            "--students",
            "dev",
            "--seed",
            str(seed),
            "--days",
            str(days_n),
            "--ablation",
            ablation,
        ]
    )
    assert rc == 0
    assert called == [partial_id]

    out = capsys.readouterr().out
    assert f"{harness} {ablation} {complete_id} seed={seed}: skip (complete)" in out
    assert f"{harness} {ablation} {partial_id} seed={seed}: skip (complete)" not in out
    assert f"{harness} {ablation} {partial_id} seed={seed}:" in out


def test_force_reruns_complete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw_dir = tmp_path / "raw"
    monkeypatch.setattr(run_harness, "RESULTS_RAW_DIR", raw_dir)

    harness, ablation, seed, days_n = "h0", "base", 1, 2
    run_id = make_run_id(harness, "ali", seed, ablation=ablation)
    _write_raw(raw_dir, run_id, days_n, "ali")

    monkeypatch.setattr(
        run_harness,
        "load_students",
        lambda _split: [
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
    mock_run = MagicMock(
        return_value=[
            {
                "day": 1,
                "snapshot": {"weak": []},
                "quiz_results": [],
                "format_failures": 0,
                "tokens": 0,
            },
            {
                "day": 2,
                "snapshot": {"weak": []},
                "quiz_results": [],
                "format_failures": 0,
                "tokens": 0,
            },
        ]
    )
    monkeypatch.setattr(run_harness, "run_student", mock_run)

    rc = run_harness.main(
        [
            "--harness",
            harness,
            "--students",
            "dev",
            "--seed",
            str(seed),
            "--days",
            str(days_n),
            "--force",
        ]
    )
    assert rc == 0
    assert mock_run.call_count == 1
    out = capsys.readouterr().out
    assert "skip (complete)" not in out
