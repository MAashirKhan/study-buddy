"""Semantic search over ingested note chunks."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

CHUNKS_PATH: Path = Path("data/chunks.json")
VECTORS_PATH: Path = Path("data/vectors.npy")
MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"

_chunks: list[dict[str, Any]] | None = None
_vectors: np.ndarray | None = None
_model: Any | None = None
_encoder: Callable[[str], np.ndarray] | None = None


def set_paths(
    chunks_path: Path | str | None = None,
    vectors_path: Path | str | None = None,
) -> None:
    """Point the lazy loader at alternate index files (used by tests)."""
    global CHUNKS_PATH, VECTORS_PATH, _chunks, _vectors
    if chunks_path is not None:
        CHUNKS_PATH = Path(chunks_path)
    if vectors_path is not None:
        VECTORS_PATH = Path(vectors_path)
    _chunks = None
    _vectors = None


def set_encoder(encoder: Callable[[str], np.ndarray] | None) -> None:
    """Inject a query encoder (avoids downloading the real model in tests)."""
    global _encoder
    _encoder = encoder


def reset() -> None:
    """Clear cached index and model state."""
    global _chunks, _vectors, _model, _encoder
    _chunks = None
    _vectors = None
    _model = None
    _encoder = None


def _ensure_loaded() -> tuple[list[dict[str, Any]], np.ndarray]:
    global _chunks, _vectors
    if _chunks is None:
        with CHUNKS_PATH.open(encoding="utf-8") as fh:
            _chunks = json.load(fh)
    if _vectors is None:
        _vectors = np.load(VECTORS_PATH).astype(np.float32, copy=False)
    if len(_chunks) != len(_vectors):
        raise ValueError(
            f"chunks/vectors length mismatch: {len(_chunks)} vs {len(_vectors)}"
        )
    return _chunks, _vectors


def _get_model() -> Any:
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(MODEL_NAME)
    return _model


def _encode_query(query: str) -> np.ndarray:
    if _encoder is not None:
        q = np.asarray(_encoder(query), dtype=np.float32)
    else:
        model = _get_model()
        q = model.encode(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        q = np.asarray(q, dtype=np.float32)
    if q.ndim != 1:
        q = q.reshape(-1)
    return q


def search_notes(query: str, k: int = 4) -> list[dict[str, Any]]:
    """
    Return top-k chunks for query as
    {chunk_id, pdf, page, score, text}, sorted by score descending.
    """
    if k <= 0:
        return []

    chunks, vectors = _ensure_loaded()
    q = _encode_query(query)
    scores = vectors @ q
    top_idx = np.argsort(scores)[::-1][: min(k, len(scores))]

    results: list[dict[str, Any]] = []
    for i in top_idx:
        chunk = chunks[int(i)]
        results.append(
            {
                "chunk_id": chunk["chunk_id"],
                "pdf": chunk["pdf"],
                "page": chunk["page"],
                "score": float(scores[int(i)]),
                "text": chunk["text"],
            }
        )
    return results
