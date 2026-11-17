"""Ask a single question through a harness.

Usage:
  python -m experiments.ask --harness h1 "your question"
"""

from __future__ import annotations

import argparse
import json
import sys

from src.harness import get_harness


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ask Study Buddy a question.")
    parser.add_argument(
        "--harness",
        required=True,
        help="Harness name (h0, h1, ...)",
    )
    parser.add_argument("question", help="Question to ask")
    args = parser.parse_args(argv)

    harness = get_harness(args.harness)
    run_id = f"ask_{args.harness}"
    result = harness.answer(args.question, run_id=run_id, reply_type="answer")

    print(result["answer"])
    print()
    print("cited_pages:", json.dumps(result["cited_pages"], ensure_ascii=False))
    print("retrieved:", json.dumps(result["retrieved"], ensure_ascii=False))
    print("steps:", result["steps"])
    print("tokens:", result["tokens"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
