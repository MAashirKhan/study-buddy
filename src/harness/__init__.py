"""Harness registry."""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.harness.base import Harness, parse_pages
from src.harness.h0 import H0SingleCall
from src.harness.h1 import H1RetrieveThenAnswer
from src.harness.h2 import H2ToolLoop
from src.harness.h3 import H3PlannerExecutor
from src.harness.h4 import H4ToolLoopMemory

if TYPE_CHECKING:
    from src.harness.h5 import H5Verified as H5Verified

_HARNESSES: dict[str, type[Harness]] = {
    "h0": H0SingleCall,
    "h1": H1RetrieveThenAnswer,
    "h2": H2ToolLoop,
    "h3": H3PlannerExecutor,
    "h4": H4ToolLoopMemory,
}


def get_harness(name: str) -> Harness:
    """Return an instance of the named harness (e.g. ``\"h0\"``, ``\"h1\"``)."""
    key = name.strip().lower()
    if key == "h5":
        # Lazy import avoids checker ↔ harness circular import at package load.
        from src.harness.h5 import H5Verified

        return H5Verified()
    try:
        cls = _HARNESSES[key]
    except KeyError as exc:
        known = ", ".join(sorted([*_HARNESSES, "h5"]))
        raise ValueError(f"Unknown harness {name!r}. Known: {known}") from exc
    return cls()


def __getattr__(name: str) -> type[Harness]:
    if name == "H5Verified":
        from src.harness.h5 import H5Verified

        return H5Verified
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "Harness",
    "H0SingleCall",
    "H1RetrieveThenAnswer",
    "H2ToolLoop",
    "H3PlannerExecutor",
    "H4ToolLoopMemory",
    "H5Verified",
    "get_harness",
    "parse_pages",
]
