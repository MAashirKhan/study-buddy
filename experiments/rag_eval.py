"""Evaluate RAG retrieval hit rate on data/rag_eval.json."""

from __future__ import annotations

import json
from pathlib import Path

from src.rag.search import search_notes

EVAL_PATH: Path = Path("data/rag_eval.json")


def main() -> None:
    with EVAL_PATH.open(encoding="utf-8") as fh:
        items = json.load(fh)
    if not isinstance(items, list) or not items:
        raise SystemExit(f"Expected a non-empty list in {EVAL_PATH}")

    hits = 0
    for item in items:
        question = item["question"]
        want_pdf = item["pdf"]
        want_page = item["page"]
        results = search_notes(question, k=4)
        found = any(
            r["pdf"] == want_pdf and r["page"] == want_page for r in results
        )
        hits += int(found)
        status = "HIT" if found else "MISS"
        print(
            f"{status}\tpdf={want_pdf}\tpage={want_page}\t"
            f"q={question!r}"
        )
        if not found:
            for i, r in enumerate(results, start=1):
                snippet = r["text"][:120]
                print(
                    f"  top{i}\tpdf={r['pdf']}\tpage={r['page']}\t"
                    f"score={r['score']:.4f}\ttext={snippet!r}"
                )

    n = len(items)
    rate = hits / n
    print(f"Hit rate: {hits}/{n} = {rate:.2%}")


if __name__ == "__main__":
    main()
