"""Shared harness interface and citation parsing."""

from __future__ import annotations

import re
from typing import Any


_SOURCE_ENTRY = re.compile(r"^(.+?)\s+p(\d+)$", re.IGNORECASE)


def parse_pages(text: str) -> list[dict[str, Any]]:
    """
    Parse a final line like:
      Sources: LoRA_addendum.pdf p4; topic10_memory.pdf p5
    into [{pdf, page}, ...]. Returns [] if missing or malformed.
    """
    if not text or not str(text).strip():
        return []

    lines = str(text).strip().splitlines()
    last = lines[-1].strip()
    if not last.startswith("Sources:"):
        return []

    rest = last[len("Sources:") :].strip()
    if not rest:
        return []

    cited: list[dict[str, Any]] = []
    for part in rest.split(";"):
        entry = part.strip()
        if not entry:
            return []
        match = _SOURCE_ENTRY.match(entry)
        if match is None:
            return []
        cited.append({"pdf": match.group(1), "page": int(match.group(2))})
    return cited


def usage_tokens(usage: dict[str, Any] | None) -> int:
    """Extract total token count from an OpenAI-style usage dict."""
    if not usage:
        return 0
    total = usage.get("total_tokens")
    if total is None:
        return 0
    return int(total)


class Harness:
    """Base tutor harness. Subclasses set ``name`` and implement ``answer``."""

    name: str = ""

    def __init__(self) -> None:
        self._history: list[dict[str, str]] = []
        self.student_id: str | None = None
        self.student_name: str | None = None
        self.day: int | None = None
        self.run_id: str | None = None

    def start_session(
        self,
        student_id: str,
        student_name: str,
        day: int,
        *,
        run_id: str | None = None,
    ) -> None:
        """Clear short-term history and store the active student/day ids."""
        self._history = []
        self.student_id = student_id
        self.student_name = student_name
        self.day = day
        self.run_id = run_id
        # Bind for grade_answer → record_result (scores; LLM never sets them).
        from src.planner import set_session

        set_session(student_id, day)

    def chat(self, role: str, content: str) -> None:
        """Append a message to the short-term session history."""
        self._history.append({"role": role, "content": content})

    def end_session(self) -> None:
        """End the session. Default: clear short-term history."""
        self._history = []
        self.student_id = None
        self.student_name = None
        self.day = None
        self.run_id = None
        from src.planner import clear_session

        clear_session()

    def answer(
        self,
        question: str,
        run_id: str,
        *,
        reply_type: str,
    ) -> dict[str, Any]:
        """
        Return:
          answer (str),
          cited_pages (list[{pdf, page}]),
          retrieved (list[{pdf, page}]),
          steps (int),
          tokens (int).

        ``reply_type`` is required (plan / answer / other) from the caller —
        never defaulted, never inferred from the reply. Only H5 verifies with
        it. Implementations must include the current session history in the
        prompt.
        """
        raise NotImplementedError
