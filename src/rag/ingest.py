"""Ingest PDFs into chunked text + embedding vectors."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import numpy as np
import pdfplumber

PDF_DIR: Path = Path("data/pdfs")
CHUNKS_PATH: Path = Path("data/chunks.json")
VECTORS_PATH: Path = Path("data/vectors.npy")
MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE: int = 200
OVERLAP: int = 40
X_TOLERANCE: float = 1.5
GLUED_TOKEN_MIN_LEN: int = 20


def save_chunks(chunks: list[dict], path: Path) -> None:
    """Write chunks.json with UTF-8 (preserve curly quotes, em dashes, etc.)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(chunks, fh, ensure_ascii=False, indent=2)


def load_chunks(path: Path) -> list[dict]:
    """Read chunks.json as UTF-8."""
    with Path(path).open(encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError(f"Expected a list of chunks in {path}")
    return data


def drop_single_char_lines(text: str) -> str:
    """Drop watermark-style lines that are only a single character (e.g. i/s/m)."""
    kept: list[str] = []
    for line in text.splitlines():
        if len(line.strip()) == 1:
            continue
        kept.append(line)
    return "\n".join(kept)


def clean_text(text: str) -> str:
    """Drop single-char lines, then collapse whitespace."""
    text = drop_single_char_lines(text)
    return " ".join(text.split())


def _is_letter_or_punct(ch: str) -> bool:
    if ch.isalpha():
        return True
    return unicodedata.category(ch).startswith("P")


def is_glued_token(token: str) -> bool:
    """True if token is longer than 20 chars and only letters/punctuation."""
    return len(token) > GLUED_TOKEN_MIN_LEN and all(
        _is_letter_or_punct(ch) for ch in token
    )


def glued_token_stats(text: str) -> tuple[int, int, float]:
    """
    Return (glued_count, total_tokens, percent_glued).
    percent_glued is 0.0 when there are no tokens.
    """
    tokens = text.split()
    total = len(tokens)
    if total == 0:
        return 0, 0, 0.0
    glued = sum(1 for t in tokens if is_glued_token(t))
    return glued, total, 100.0 * glued / total


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = OVERLAP,
) -> list[str]:
    """Split cleaned text into word windows; never returns empty strings."""
    words = text.split()
    if not words:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be in [0, chunk_size)")

    step = chunk_size - overlap
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start += step
    return chunks


def chunks_from_pages(
    pages: list[tuple[str, int, str]],
    chunk_size: int = CHUNK_SIZE,
    overlap: int = OVERLAP,
) -> list[dict]:
    """
    Build chunk dicts from (pdf, page, text) triples.
    Each page is chunked independently so no chunk spans pages.
    """
    chunks: list[dict] = []
    for pdf_name, page, raw in pages:
        cleaned = clean_text(raw)
        if not cleaned:
            continue
        for local_idx, piece in enumerate(
            chunk_text(cleaned, chunk_size=chunk_size, overlap=overlap)
        ):
            chunks.append(
                {
                    "chunk_id": f"{pdf_name}::p{page}::c{local_idx}",
                    "pdf": pdf_name,
                    "page": page,
                    "text": piece,
                }
            )
    return chunks


def extract_pdf_pages(pdf_path: Path) -> list[tuple[str, int, str]]:
    """Return (pdf filename, 1-based page, raw text) for every page."""
    pdf_name = pdf_path.name
    pages: list[tuple[str, int, str]] = []
    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            raw = page.extract_text(x_tolerance=X_TOLERANCE) or ""
            pages.append((pdf_name, page_num, raw))
    return pages


def _print_glued_metrics(pages: list[tuple[str, int, str]]) -> None:
    """Print glued-token % per PDF and overall (on cleaned page text)."""
    by_pdf: dict[str, list[str]] = {}
    for pdf_name, _page, raw in pages:
        cleaned = clean_text(raw)
        if not cleaned:
            continue
        by_pdf.setdefault(pdf_name, []).append(cleaned)

    overall_glued = 0
    overall_total = 0
    for pdf_name in sorted(by_pdf):
        text = " ".join(by_pdf[pdf_name])
        glued, total, pct = glued_token_stats(text)
        print(f"Glued tokens {pdf_name}: {pct:.2f}% ({glued}/{total})")
        overall_glued += glued
        overall_total += total

    if overall_total == 0:
        overall_pct = 0.0
    else:
        overall_pct = 100.0 * overall_glued / overall_total
    print(
        f"Glued tokens overall: {overall_pct:.2f}% "
        f"({overall_glued}/{overall_total})"
    )


def ingest(
    pdf_dir: Path = PDF_DIR,
    chunks_path: Path = CHUNKS_PATH,
    vectors_path: Path = VECTORS_PATH,
    model_name: str = MODEL_NAME,
) -> tuple[int, int, int]:
    """
    Read PDFs, chunk, embed, and write chunks.json + vectors.npy.
    Returns (n_pdfs, n_pages, n_chunks).
    """
    pdf_dir = Path(pdf_dir)
    pdf_paths = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDFs found in {pdf_dir}")

    all_pages: list[tuple[str, int, str]] = []
    for pdf_path in pdf_paths:
        all_pages.extend(extract_pdf_pages(pdf_path))

    n_pages = len(all_pages)
    chunks = chunks_from_pages(all_pages)
    if not chunks:
        raise RuntimeError("No non-empty text chunks produced from PDFs")

    # Lazy import: keep `import src.rag.ingest` cheap for unit tests.
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    texts = [c["text"] for c in chunks]
    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    vectors = np.asarray(vectors, dtype=np.float32)

    chunks_path = Path(chunks_path)
    vectors_path = Path(vectors_path)
    save_chunks(chunks, chunks_path)
    vectors_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(vectors_path, vectors)

    _print_glued_metrics(all_pages)

    return len(pdf_paths), n_pages, len(chunks)


def main() -> None:
    n_pdfs, n_pages, n_chunks = ingest()
    print(f"PDFs: {n_pdfs}")
    print(f"Pages: {n_pages}")
    print(f"Chunks: {n_chunks}")


if __name__ == "__main__":
    main()
