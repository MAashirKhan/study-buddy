"""H5 Step-13 ablation names → constructor flags."""

from __future__ import annotations

from typing import Any

# Ablation name turns that one feature OFF; base leaves all on.
KNOWN_ABLATIONS: tuple[str, ...] = (
    "base",
    "verification",
    "memory",
    "forgetting",
    "planner",
)

_ALL_ON: dict[str, bool] = {
    "verification": True,
    "memory": True,
    "forgetting": True,
    "planner": True,
}


def h5_flags_for_ablation(ablation: str) -> dict[str, bool]:
    """
    Map ``--ablation`` to ``H5Verified`` kwargs.

    - ``base`` → all True
    - ``verification`` / ``memory`` / ``forgetting`` / ``planner`` → that flag False
    - any other value → ``ValueError``
    """
    key = str(ablation).strip()
    if key == "base":
        return dict(_ALL_ON)
    if key in ("verification", "memory", "forgetting", "planner"):
        flags = dict(_ALL_ON)
        flags[key] = False
        return flags
    known = ", ".join(KNOWN_ABLATIONS)
    raise ValueError(f"Unknown ablation {ablation!r}. Known: {known}")


def validate_harness_ablation(harness: str, ablation: str) -> dict[str, Any]:
    """
    Validate harness/ablation pair.

    Non-``base`` ablations require harness ``h5``. Returns H5 flags when
    harness is h5 (ignored by other harnesses).
    """
    name = str(harness).strip().lower()
    abl = str(ablation).strip()
    flags = h5_flags_for_ablation(abl)
    if abl != "base" and name != "h5":
        raise ValueError(
            f"--ablation {abl!r} is only valid with --harness h5, "
            f"got {harness!r}"
        )
    return flags
