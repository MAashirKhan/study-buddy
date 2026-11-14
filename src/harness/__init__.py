"""Harness registry."""

from __future__ import annotations

from src.harness.base import Harness, parse_pages
from src.harness.h0 import H0SingleCall
from src.harness.h1 import H1RetrieveThenAnswer
from src.harness.h2 import H2ToolLoop
from src.harness.h4 import H4ToolLoopMemory

_HARNESSES: dict[str, type[Harness]] = {
    "h0": H0SingleCall,
    "h1": H1RetrieveThenAnswer,
    "h2": H2ToolLoop,
    "h4": H4ToolLoopMemory,
}


def get_harness(name: str) -> Harness:
    """Return an instance of the named harness (e.g. ``\"h0\"``, ``\"h1\"``)."""
    key = name.strip().lower()
    try:
        cls = _HARNESSES[key]
    except KeyError as exc:
        known = ", ".join(sorted(_HARNESSES))
        raise ValueError(f"Unknown harness {name!r}. Known: {known}") from exc
    return cls()


__all__ = [
    "Harness",
    "H0SingleCall",
    "H1RetrieveThenAnswer",
    "H2ToolLoop",
    "H4ToolLoopMemory",
    "get_harness",
    "parse_pages",
]
