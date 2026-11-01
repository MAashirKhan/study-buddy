"""LLM settings loaded from environment (.env)."""

from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()


def _require(name: str) -> str:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        raise RuntimeError(
            f"Missing required environment variable: {name}. "
            f"Set it in .env (or the environment)."
        )
    return value.strip()


API_KEY: str = _require("LLM_API_KEY")
BASE_URL: str = _require("LLM_BASE_URL")
MODEL: str = _require("LLM_MODEL")
TEMPERATURE: float = 0
MAX_TOKENS: int = 800
