"""H0: single LLM call, no tools or retrieval."""

from __future__ import annotations

from typing import Any

from src.harness.base import Harness, usage_tokens
from src.llm import llm_with_usage

_SYSTEM = "You are a tutor for the AI4015 course. Answer briefly."


class H0SingleCall(Harness):
    name = "h0"

    def answer(
        self,
        question: str,
        run_id: str,
        *,
        reply_type: str,
    ) -> dict[str, Any]:
        del reply_type  # H0 does not verify by reply type.
        messages = [
            {"role": "system", "content": _SYSTEM},
            *self._history,
            {"role": "user", "content": question},
        ]
        text, usage = llm_with_usage(messages, run_id=run_id)
        return {
            "answer": text,
            "cited_pages": [],
            "retrieved": [],
            "steps": 1,
            "tokens": usage_tokens(usage),
        }
