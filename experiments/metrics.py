"""CLI for offline Study Buddy metrics.

Usage:
  python -m experiments.metrics --raw results/raw --traces traces --out results
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.metrics import DuplicateRunError, run_metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compute Study Buddy metrics from day lines + traces."
    )
    parser.add_argument(
        "--raw",
        type=Path,
        default=Path("results/raw"),
        help="Directory of simulator day JSONL files (default results/raw)",
    )
    parser.add_argument(
        "--traces",
        type=Path,
        default=Path("traces"),
        help="Directory of trace JSONL files (default traces)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results"),
        help="Output directory for CSV/MD reports (default results)",
    )
    args = parser.parse_args(argv)

    try:
        rows = run_metrics(args.raw, args.traces, args.out)
    except DuplicateRunError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Wrote {len(rows)} run(s) -> "
        f"{args.out / 'summary.csv'}, "
        f"{args.out / 'summary_by_harness.csv'}, "
        f"{args.out / 'execution_report.md'}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
