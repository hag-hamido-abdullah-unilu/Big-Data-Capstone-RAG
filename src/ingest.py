"""
ingest.py
---------
Loads raw documents (PDF/TXT) from data/raw/, extracts text, cleans it,
splits it into chunks, and saves chunks to data/processed/ as JSON.

Usage:
  python src/ingest.py

Dependencies for PDF:
  pip install pymupdf
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Dict, Any, Optional

# PDF extraction dependency:
try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None


RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

CHUNK_WORDS = 350
OVERLAP_WORDS = 60

SUPPORTED_EXTS = {".pdf", ".txt"}


@dataclass
class Chunk:
    """A single text chunk with metadata."""
    chunk_id: int
    text: str
    doc_name: str
    source_type: str  # "pdf" or "txt"
    page: Optional[int] = None


def ensure_dirs() -> None:
    """Create processed directory if it does not exist."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def extract_text_from_pdf(pdf_path: Path) -> List[Dict[str, Any]]:
    """Extract text from a PDF page by page."""
    if fitz is None:
        raise RuntimeError("PyMuPDF is not installed. Install it with: pip install pymupdf")

    pages = []
    with fitz.open(pdf_path) as doc:
        for i in range(len(doc)):
            page = doc.load_page(i)
            text = page.get_text("text")
            pages.append({"page": i + 1, "text": text})
    return pages


def extract_text_from_txt(txt_path: Path) -> str:
    """
    Read text from a .txt file with encoding fallback.
    Many Windows text files are UTF-16 or ANSI (latin-1/cp1252).
    """
    raw_bytes = txt_path.read_bytes()

    for enc in ("utf-8", "utf-16", "utf-16-le", "utf-16-be", "cp1252", "latin-1"):
        try:
            return raw_bytes.decode(enc)
        except UnicodeDecodeError:
            continue

    # Final fallback (should almost never happen)
    return raw_bytes.decode("utf-8", errors="ignore")


def clean_text(text: str) -> str:
    """Basic cleaning: normalize whitespace and remove repeated blank lines."""
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_into_chunks_words(text: str, chunk_words: int, overlap_words: int) -> List[str]:
    """Split text into chunks using word counts with overlap."""
    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0
    n = len(words)

    while start < n:
        end = min(start + chunk_words, n)
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)

        if end == n:
            break
        start = max(0, end - overlap_words)

    return chunks


def process_pdf(pdf_path: Path) -> Dict[str, Any]:
    """Process PDF: extract per page, clean, chunk, save with page metadata."""
    doc_name = pdf_path.name
    pages = extract_text_from_pdf(pdf_path)

    all_chunks: List[Chunk] = []
    chunk_id = 1

    for p in pages:
        page_num = p["page"]
        page_text = clean_text(p["text"])

        print(f"[DEBUG] {doc_name} page {page_num} chars after cleaning: {len(page_text)}")

        page_chunks = split_into_chunks_words(page_text, CHUNK_WORDS, OVERLAP_WORDS)
        for ch in page_chunks:
            all_chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    text=ch,
                    doc_name=doc_name,
                    source_type="pdf",
                    page=page_num,
                )
            )
            chunk_id += 1

    return {
        "doc_name": doc_name,
        "source_type": "pdf",
        "chunk_words": CHUNK_WORDS,
        "overlap_words": OVERLAP_WORDS,
        "num_chunks": len(all_chunks),
        "chunks": [asdict(c) for c in all_chunks],
    }


def process_txt(txt_path: Path) -> Dict[str, Any]:
    """Process TXT: read, clean, chunk, save."""
    doc_name = txt_path.name
    text = extract_text_from_txt(txt_path)

    print(f"[DEBUG] {doc_name} raw chars: {len(text)}")
    print(f"[DEBUG] {doc_name} raw preview: {text[:200]!r}")

    text = clean_text(text)

    print(f"[DEBUG] {doc_name} chars after cleaning: {len(text)}")
    print(f"[DEBUG] {doc_name} clean preview: {text[:200]!r}")

    chunk_texts = split_into_chunks_words(text, CHUNK_WORDS, OVERLAP_WORDS)

    all_chunks: List[Chunk] = []
    for i, ch in enumerate(chunk_texts, start=1):
        all_chunks.append(
            Chunk(
                chunk_id=i,
                text=ch,
                doc_name=doc_name,
                source_type="txt",
                page=None,
            )
        )

    if len(all_chunks) == 0:
        print(f"[WARNING] No chunks created for {doc_name}. The file may be empty or not readable text.")

    return {
        "doc_name": doc_name,
        "source_type": "txt",
        "chunk_words": CHUNK_WORDS,
        "overlap_words": OVERLAP_WORDS,
        "num_chunks": len(all_chunks),
        "chunks": [asdict(c) for c in all_chunks],
    }


def save_json(data: Dict[str, Any], output_path: Path) -> None:
    """Save dict as pretty JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def ingest_all() -> None:
    """Ingest all supported docs in data/raw/ and write processed JSON files."""
    ensure_dirs()

    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Raw folder not found: {RAW_DIR.resolve()}")

    files = [p for p in RAW_DIR.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS]
    if not files:
        print(f"No supported files found in {RAW_DIR.resolve()} (PDF/TXT).")
        return

    print(f"Found {len(files)} file(s) in {RAW_DIR}.")

    for path in files:
        ext = path.suffix.lower()
        print(f"\nProcessing: {path.name}")

        try:
            if ext == ".pdf":
                result = process_pdf(path)
            elif ext == ".txt":
                result = process_txt(path)
            else:
                print(f"Skipping unsupported file: {path.name}")
                continue

            out_path = PROCESSED_DIR / f"{path.stem}_chunks.json"
            save_json(result, out_path)

            print(f"Saved: {out_path} | chunks: {result['num_chunks']}")

        except Exception as e:
            print(f"Error processing {path.name}: {e}")


if __name__ == "__main__":
    ingest_all()
