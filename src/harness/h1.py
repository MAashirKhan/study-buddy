"""H1: retrieve top chunks, then one LLM call grounded in those notes."""

from __future__ import annotations

from typing import Any

from src.harness.base import Harness, parse_pages, usage_tokens
from src.llm import llm_with_usage
from src.rag.search import search_notes

_SYSTEM = (
    "Answer only from the given notes. "
    'If the notes do not contain the answer, say "Not found in the notes." '
    "End with one Sources: line that lists the real PDF filenames and page "
    "numbers from the notes you used, e.g. "
    "Sources: LoRA_addendum.pdf p4; topic10_memory.pdf p5 "
    "(never write placeholder tokens like <pdf> or p<page>)."
)


class H1RetrieveThenAnswer(Harness):
    name = "h1"

    def answer(
        self,
        question: str,
        run_id: str,
        *,
        reply_type: str,
    ) -> dict[str, Any]:
        del reply_type  # H1 does not verify by reply type.
        chunks = search_notes(question, k=4)
        retrieved = [{"pdf": c["pdf"], "page": c["page"]} for c in chunks]

        note_blocks = [
            f"[{c['pdf']} p{c['page']}]\n{c['text']}" for c in chunks
        ]
        notes = "\n\n".join(note_blocks)
        user_content = f"{notes}\n\nQuestion: {question}" if notes else f"Question: {question}"

        messages = [
            {"role": "system", "content": _SYSTEM},
            *self._history,
            {"role": "user", "content": user_content},
        ]
        text, usage = llm_with_usage(messages, run_id=run_id)
        return {
            "answer": text,
            "cited_pages": parse_pages(text),
            "retrieved": retrieved,
            "steps": 1,
            "tokens": usage_tokens(usage),
        }
