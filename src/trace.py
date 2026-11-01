"""Append-only JSONL traces for harness / LLM runs."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TRACES_DIR: Path = Path("traces")


def log(
    run_id: str,
    step: str,
    kind: str,
    data: Any,
    tokens: dict[str, Any] | None = None,
) -> None:
    """Append one timestamped JSON line to traces/{run_id}.jsonl."""
    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "step": step,
        "kind": kind,
        "data": data,
        "tokens": tokens,
    }
    path = TRACES_DIR / f"{run_id}.jsonl"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
