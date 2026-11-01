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

    def answer(self, question: str, run_id: str) -> dict[str, Any]:
        """
        Return:
          answer (str),
          cited_pages (list[{pdf, page}]),
          retrieved (list[{pdf, page}]),
          steps (int),
          tokens (int).
        """
        raise NotImplementedError
