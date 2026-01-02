"""
embed_store.py
--------------
Loads chunked documents (JSON) from data/processed/, creates embeddings for each
chunk, builds a FAISS index, and saves:

1) FAISS index in index/faiss_index/faiss.index
2) Metadata mapping in index/faiss_index/metadata.json

This version includes extra debug messages to help you understand why a file
is considered "empty" (e.g., chunks list is empty, or chunk texts are empty).

Usage:
  python src/embed_store.py

Dependencies:
  pip install sentence-transformers faiss-cpu numpy
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer

try:
    import faiss  # faiss-cpu
except ImportError as e:
    raise RuntimeError("FAISS is not installed. Install it with: pip install faiss-cpu") from e


# ----------------------------
# Configuration (edit if needed)
# ----------------------------
PROCESSED_DIR = Path("data/processed")
INDEX_DIR = Path("index/faiss_index")

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Similarity choice:
# - "cosine" => normalize vectors + inner product
# - "l2"     => Euclidean distance
SIMILARITY = "cosine"  # "cosine" or "l2"

# Optional filters
MIN_CHARS_PER_CHUNK = 30  # skip very small chunks that add noise
BATCH_SIZE = 64


@dataclass
class MetaRow:
    """
    Metadata for a single vector stored in FAISS.
    vector_id equals the row position of this chunk in the embeddings matrix.
    """
    vector_id: int
    doc_name: str
    source_type: str
    chunk_id: int
    page: Optional[int]
    text: str


def ensure_dirs() -> None:
    """Create index directory if it does not exist."""
    INDEX_DIR.mkdir(parents=True, exist_ok=True)


def load_processed_json_files() -> List[Path]:
    """Return all processed chunk JSON files in data/processed/."""
    if not PROCESSED_DIR.exists():
        raise FileNotFoundError(f"Processed folder not found: {PROCESSED_DIR.resolve()}")
    return sorted([p for p in PROCESSED_DIR.glob("*_chunks.json") if p.is_file()])


def safe_read_json(path: Path) -> Dict[str, Any]:
    """Read JSON safely and return a dict."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"[ERROR] Could not read JSON: {path.name} -> {e}")
        return {}


def extract_chunks_list(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Extract chunk list from different possible schemas.
    Expected main schema:
      {"chunks": [ { "text": "...", ...}, ... ] }

    If schema differs, we try a few fallbacks.
    """
    chunks = data.get("chunks")
    if isinstance(chunks, list):
        return chunks

    # Fallback 1: sometimes stored under "documents" or "data"
    for key in ("documents", "data", "items"):
        maybe = data.get(key)
        if isinstance(maybe, list):
            return maybe

    return []


def build_embeddings(model: SentenceTransformer, texts: List[str]) -> np.ndarray:
    """
    Create embeddings for a list of texts.
    Returns a float32 numpy array of shape (n, dim).
    """
    emb = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=(SIMILARITY == "cosine"),
    )
    return emb.astype("float32")


def build_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    """Build a FAISS index based on SIMILARITY setting."""
    if embeddings.ndim != 2:
        raise ValueError("Embeddings must be a 2D array.")

    dim = embeddings.shape[1]

    if SIMILARITY == "cosine":
        index = faiss.IndexFlatIP(dim)
    elif SIMILARITY == "l2":
        index = faiss.IndexFlatL2(dim)
    else:
        raise ValueError("SIMILARITY must be either 'cosine' or 'l2'.")

    index.add(embeddings)
    return index


def save_index_and_metadata(index: faiss.Index, metadata: List[MetaRow]) -> Tuple[Path, Path]:
    """Save FAISS index and metadata to disk."""
    ensure_dirs()

    index_path = INDEX_DIR / "faiss.index"
    meta_path = INDEX_DIR / "metadata.json"

    faiss.write_index(index, str(index_path))
    meta_json = [m.__dict__ for m in metadata]
    meta_path.write_text(json.dumps(meta_json, ensure_ascii=False, indent=2), encoding="utf-8")

    return index_path, meta_path


def debug_file_summary(fp: Path, data: Dict[str, Any], chunks: List[Dict[str, Any]]) -> None:
    """Print useful debug info when a file seems empty or problematic."""
    num_chunks_field = data.get("num_chunks")
    doc_name = data.get("doc_name", fp.name)
    print(f"[DEBUG] File: {fp.name} | doc_name: {doc_name} | num_chunks field: {num_chunks_field}")
    print(f"[DEBUG] chunks list length: {len(chunks)}")

    # If chunks exist, show first chunk keys and short preview
    if len(chunks) > 0:
        first = chunks[0]
        print(f"[DEBUG] first chunk keys: {list(first.keys())}")
        txt = (first.get("text") or "").strip()
        print(f"[DEBUG] first chunk text length: {len(txt)}")
        if txt:
            print(f"[DEBUG] first chunk preview: {txt[:200]}")
    else:
        # Very common reason: PDF is scanned (image-based) => ingest extracted empty text.
        print("[HINT] If this JSON is empty, your source PDF might be scanned (image-based) "
              "or text extraction failed in ingest.py.")


def main() -> None:
    files = load_processed_json_files()
    if not files:
        print(f"No processed chunk files found in {PROCESSED_DIR.resolve()}.")
        print("Run ingest.py first to generate *_chunks.json files.")
        return

    print(f"Found {len(files)} processed file(s) in {PROCESSED_DIR}.")

    all_texts: List[str] = []
    meta_rows: List[MetaRow] = []
    vector_id = 0

    total_files_skipped = 0
    total_chunks_seen = 0
    total_chunks_empty_text = 0
    total_chunks_too_short = 0

    for fp in files:
        data = safe_read_json(fp)
        if not data:
            total_files_skipped += 1
            continue

        chunks = extract_chunks_list(data)
        if not chunks:
            print(f"Skipping empty file: {fp.name}")
            debug_file_summary(fp, data, chunks)
            total_files_skipped += 1
            continue

        added_from_file = 0
        for ch in chunks:
            total_chunks_seen += 1

            text = (ch.get("text") or "").strip()
            if not text:
                total_chunks_empty_text += 1
                continue

            if len(text) < MIN_CHARS_PER_CHUNK:
                total_chunks_too_short += 1
                continue

            doc_name = ch.get("doc_name") or data.get("doc_name") or fp.name
            source_type = ch.get("source_type") or data.get("source_type") or "unknown"
            chunk_id = int(ch.get("chunk_id") or 0)

            page = ch.get("page")
            page = int(page) if page is not None else None

            all_texts.append(text)
            meta_rows.append(
                MetaRow(
                    vector_id=vector_id,
                    doc_name=str(doc_name),
                    source_type=str(source_type),
                    chunk_id=chunk_id,
                    page=page,
                    text=text,
                )
            )
            vector_id += 1
            added_from_file += 1

        if added_from_file == 0:
            print(f"Skipping file with no usable chunk texts: {fp.name}")
            debug_file_summary(fp, data, chunks)
            total_files_skipped += 1
        else:
            print(f"Loaded usable chunks from {fp.name}: {added_from_file}")

    # Global summary
    print("\n--- Summary ---")
    print(f"Files processed: {len(files)}")
    print(f"Files skipped:   {total_files_skipped}")
    print(f"Chunks seen:     {total_chunks_seen}")
    print(f"Empty texts:     {total_chunks_empty_text}")
    print(f"Too short:       {total_chunks_too_short}")
    print(f"Usable chunks:   {len(all_texts)}")

    if not all_texts:
        print("\nNo valid text chunks found.")
        print("Check your processed JSON files OR rerun ingest.py with a real text-based PDF/TXT.")
        print("If your PDF is scanned (images), you will need OCR to extract text.")
        return

    # Load embedding model
    print(f"\nLoading embedding model: {EMBED_MODEL_NAME}")
    model = SentenceTransformer(EMBED_MODEL_NAME)

    # Create embeddings
    embeddings = build_embeddings(model, all_texts)
    print(f"Embeddings shape: {embeddings.shape}")

    # Build FAISS index
    index = build_faiss_index(embeddings)
    print(f"FAISS index size (ntotal): {index.ntotal}")

    # Save outputs
    index_path, meta_path = save_index_and_metadata(index, meta_rows)
    print("\nSaved outputs:")
    print(f"- FAISS index: {index_path}")
    print(f"- Metadata:    {meta_path}")
    print("\nDone.")


if __name__ == "__main__":
    main()
