"""Run the day simulator for every student in a split.

Usage:
  python experiments/run_harness.py --harness h0 --students dev --seed 1 --days 7
"""

from __future__ import annotations

import argparse
import sys

from src.memory.store import reset as reset_memory
from src.simulate import run_student
from src.students import load_students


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
    args = parser.parse_args(argv)

    records = load_students(args.students)
    for record in records:
        # Independent runs: clear this student's long-term memory first.
        reset_memory(str(record["id"]))
        days = run_student(
            args.harness,
            record,
            days=args.days,
            seed=args.seed,
        )
        summary = _summarize(days)
        print(f"{args.harness} {record['id']} seed={args.seed}: {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
