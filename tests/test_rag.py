"""Unit tests for RAG chunking and search (no real encoder / model download)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.rag.ingest import (
    CHUNK_SIZE,
    OVERLAP,
    chunk_text,
    chunks_from_pages,
    clean_text,
    glued_token_stats,
    is_glued_token,
    load_chunks,
    save_chunks,
)
from src.rag import search as search_mod


@pytest.fixture(autouse=True)
def _fake_encoder_only(monkeypatch: pytest.MonkeyPatch):
    """Every RAG test must use an injected encoder; never load MiniLM."""

    def _forbid_real_model(*_args, **_kwargs):
        raise RuntimeError("tests must use the fake encoder only")

    search_mod.reset()
    search_mod.set_encoder(
        lambda _q: np.array([1.0, 0.0, 0.0], dtype=np.float32)
    )
    monkeypatch.setattr(search_mod, "_get_model", _forbid_real_model)
    try:
        yield
    finally:
        search_mod.reset()


def test_clean_text_collapses_whitespace() -> None:
    assert clean_text("  aa\n\tbb   c  ") == "aa bb c"


def test_clean_text_drops_single_char_lines() -> None:
    raw = "hello\ni\nworld\ns\nm\nok"
    assert clean_text(raw) == "hello world ok"


def test_glued_token_metric() -> None:
    glued = "a" * 25  # letters only, length > 20
    punct_glued = "word-" + ("x" * 20)  # letters + punctuation, length > 20
    short = "a" * 20  # not longer than 20
    with_digit = ("a" * 20) + "1"  # has a digit → not glued

    assert is_glued_token(glued)
    assert is_glued_token(punct_glued)
    assert not is_glued_token(short)
    assert not is_glued_token(with_digit)
    assert not is_glued_token("hello")

    text = f"hello {glued} world {short} {with_digit}"
    count, total, pct = glued_token_stats(text)
    assert total == 5
    assert count == 1
    assert pct == pytest.approx(20.0)

    assert glued_token_stats("") == (0, 0, 0.0)


def test_chunking_overlap_and_size() -> None:
    words = [f"w{i}" for i in range(CHUNK_SIZE + (CHUNK_SIZE - OVERLAP))]
    text = " ".join(words)
    chunks = chunk_text(text)

    assert len(chunks) == 2
    first = chunks[0].split()
    second = chunks[1].split()
    assert len(first) == CHUNK_SIZE
    assert len(second) == CHUNK_SIZE
    assert first[-OVERLAP:] == second[:OVERLAP]
    assert first[0] == "w0"
    assert second[0] == f"w{CHUNK_SIZE - OVERLAP}"


def test_chunk_never_crosses_pages() -> None:
    page1 = " ".join(f"p1_{i}" for i in range(50))
    page2 = " ".join(f"p2_{i}" for i in range(50))
    chunks = chunks_from_pages(
        [
            ("notes.pdf", 1, page1),
            ("notes.pdf", 2, page2),
        ],
        chunk_size=30,
        overlap=5,
    )

    assert chunks
    for chunk in chunks:
        tokens = chunk["text"].split()
        assert tokens
        prefixes = {t.split("_", 1)[0] for t in tokens}
        assert prefixes == {f"p{chunk['page']}"}
        assert chunk["page"] in (1, 2)


def test_empty_page_dropped() -> None:
    chunks = chunks_from_pages(
        [
            ("a.pdf", 1, "   \n\t  "),
            ("a.pdf", 2, "hello world"),
        ]
    )
    assert len(chunks) == 1
    assert chunks[0]["page"] == 2
    assert chunks[0]["text"] == "hello world"


def test_utf8_curly_quotes_and_em_dash_roundtrip(tmp_path: Path) -> None:
    text = "He said, \u201cuse attention\u201d \u2014 then paused."
    chunks = [
        {
            "chunk_id": "notes.pdf::p1::c0",
            "pdf": "notes.pdf",
            "page": 1,
            "text": text,
        }
    ]
    path = tmp_path / "chunks.json"
    save_chunks(chunks, path)

    # Explicit open() path (must be utf-8) plus helper load.
    with path.open(encoding="utf-8") as fh:
        raw = json.load(fh)
    assert raw[0]["text"] == text
    assert "\u201c" in raw[0]["text"]
    assert "\u201d" in raw[0]["text"]
    assert "\u2014" in raw[0]["text"]
    assert load_chunks(path)[0]["text"] == text


@pytest.fixture
def fake_corpus(tmp_path: Path):
    chunks = [
        {
            "chunk_id": "a.pdf::p1::c0",
            "pdf": "a.pdf",
            "page": 1,
            "text": "alpha topic",
        },
        {
            "chunk_id": "b.pdf::p2::c0",
            "pdf": "b.pdf",
            "page": 2,
            "text": "beta topic",
        },
        {
            "chunk_id": "c.pdf::p3::c0",
            "pdf": "c.pdf",
            "page": 3,
            "text": "gamma topic",
        },
    ]
    # Hand-made unit vectors: query will align with row 1 (beta).
    vectors = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    chunks_path = tmp_path / "chunks.json"
    vectors_path = tmp_path / "vectors.npy"
    save_chunks(chunks, chunks_path)
    np.save(vectors_path, vectors)

    search_mod.set_paths(chunks_path, vectors_path)
    search_mod.set_encoder(lambda _q: np.array([0.1, 0.9, 0.0], dtype=np.float32))
    yield tmp_path


def test_search_notes_top_k(fake_corpus: Path) -> None:
    results = search_mod.search_notes("anything", k=2)

    assert len(results) == 2
    assert results[0]["pdf"] == "b.pdf"
    assert results[0]["page"] == 2
    assert results[0]["chunk_id"] == "b.pdf::p2::c0"
    assert results[0]["score"] >= results[1]["score"]
    assert set(results[0]) == {"chunk_id", "pdf", "page", "score", "text"}
