"""Run the day simulator for every student in a split.

Usage:
  python experiments/run_harness.py --harness h0 --students dev --seed 1 --days 7
  python experiments/run_harness.py ... --force   # ignore existing raw files
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.harness.ablation import KNOWN_ABLATIONS, validate_harness_ablation
from src.simulate import RESULTS_RAW_DIR, make_run_id, run_student
from src.students import load_students


def count_raw_days(raw_dir: Path, run_id: str) -> int:
    """Count non-empty JSONL lines in ``raw_dir/{run_id}.jsonl`` (0 if missing)."""
    path = raw_dir / f"{run_id}.jsonl"
    if not path.is_file():
        return 0
    n = 0
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                n += 1
    return n


def is_run_complete(raw_dir: Path, run_id: str, days: int) -> bool:
    """True when the raw file already has exactly ``days`` day lines."""
    return count_raw_days(raw_dir, run_id) >= int(days)


def _summarize(days: list[dict]) -> str:
    if not days:
        return "no days"
    last = days[-1]
    weak = last["snapshot"]["weak"]
    quiz_correct = 0
    quiz_total = 0
    format_failures = 0
    tokens = 0
    for day in days:
        for q in day["quiz_results"]:
            quiz_total += 1
            if q["correct"]:
                quiz_correct += 1
        format_failures += int(day["format_failures"])
        tokens += int(day["tokens"])
    accuracy = (quiz_correct / quiz_total) if quiz_total else 0.0
    return (
        f"weak={weak} "
        f"quiz_acc={quiz_correct}/{quiz_total} ({accuracy:.2f}) "
        f"format_failures={format_failures} "
        f"tokens={tokens}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Study Buddy day simulator.")
    parser.add_argument(
        "--harness",
        required=True,
        choices=["h0", "h1", "h2", "h3", "h4", "h5"],
        help="Harness name",
    )
    parser.add_argument(
        "--students",
        required=True,
        choices=["dev", "heldout"],
        help="Student split",
    )
    parser.add_argument("--seed", type=int, default=1, help="RNG seed (default 1)")
    parser.add_argument("--days", type=int, default=7, help="Days to simulate (default 7)")
    parser.add_argument(
        "--ablation",
        default="base",
        choices=list(KNOWN_ABLATIONS),
        help=(
            "H5 ablation / run_id slot (default base). "
            "verification|memory|forgetting|planner turn that flag off; "
            "non-base requires --harness h5"
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rerun every student even if raw JSONL already has all days",
    )
    args = parser.parse_args(argv)

    try:
        validate_harness_ablation(args.harness, args.ablation)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    records = load_students(args.students)
    for record in records:
        student_id = str(record["id"])
        run_id = make_run_id(
            args.harness,
            student_id,
            args.seed,
            ablation=args.ablation,
        )
        label = (
            f"{args.harness} {args.ablation} {student_id} seed={args.seed}"
        )

        if not args.force and is_run_complete(RESULTS_RAW_DIR, run_id, args.days):
            print(f"{label}: skip (complete)")
            continue

        # Incomplete or --force: run_student resets memory/scores and
        # overwrites the raw file from day 1.
        days = run_student(
            args.harness,
            record,
            days=args.days,
            seed=args.seed,
            ablation=args.ablation,
        )
        summary = _summarize(days)
        print(f"{label}: {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
