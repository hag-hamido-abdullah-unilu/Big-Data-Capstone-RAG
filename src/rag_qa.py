"""
rag_qa.py
---------
This script loads:
- FAISS index from index/faiss_index/faiss.index
- Metadata from index/faiss_index/metadata.json

Then it:
1) Embeds the user question
2) Retrieves top-K most relevant chunks from FAISS
3) Builds a prompt with the retrieved context
4) Generates an answer using an LLM (two options):
   A) OpenAI API (recommended if you have an API key)
   B) Local Hugging Face model (optional, heavier)

By default, the script runs in a simple CLI mode.

Usage:
  python src/rag_qa.py

Dependencies:
  pip install sentence-transformers faiss-cpu numpy

Optional (OpenAI):
  pip install openai

Optional (local LLM):
  pip install transformers torch

Notes:
- Comments are in English as you requested.
- This file is designed to work with your existing ingest.py and embed_store.py outputs.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer

try:
    import faiss
except ImportError as e:
    raise RuntimeError("FAISS is not installed. Install it with: pip install faiss-cpu") from e


# ----------------------------
# Configuration (edit if needed)
# ----------------------------
INDEX_DIR = Path("index/faiss_index")
FAISS_INDEX_PATH = INDEX_DIR / "faiss.index"
METADATA_PATH = INDEX_DIR / "metadata.json"

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
SIMILARITY = "cosine"  # Must match embed_store.py ("cosine" or "l2")

TOP_K = 3  # Number of chunks to retrieve

# Choose the answer generation mode:
# - "openai" for OpenAI API
# - "local" for a local Hugging Face model
GEN_MODE = "local"

# If you use OpenAI, set environment variable OPENAI_API_KEY
# Example (PowerShell):
#   setx OPENAI_API_KEY "your_key_here"
OPENAI_MODEL = "gpt-4o-mini"

# If you use local mode, choose a small model (still may be heavy on CPU)
LOCAL_MODEL_NAME = "microsoft/phi-2"


@dataclass
class RetrievedChunk:
    """A retrieved chunk with its similarity score and metadata."""
    score: float
    doc_name: str
    source_type: str
    chunk_id: int
    page: Optional[int]
    text: str


# ----------------------------
# Loading index + metadata
# ----------------------------
def load_faiss_index() -> faiss.Index:
    """Load the FAISS index from disk."""
    if not FAISS_INDEX_PATH.exists():
        raise FileNotFoundError(f"FAISS index not found: {FAISS_INDEX_PATH.resolve()}")
    return faiss.read_index(str(FAISS_INDEX_PATH))


def load_metadata() -> List[Dict[str, Any]]:
    """Load metadata list from disk."""
    if not METADATA_PATH.exists():
        raise FileNotFoundError(f"Metadata file not found: {METADATA_PATH.resolve()}")
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


# ----------------------------
# Retrieval
# ----------------------------
def embed_question(model: SentenceTransformer, question: str) -> np.ndarray:
    """Embed the user question to a float32 vector."""
    vec = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=(SIMILARITY == "cosine"),
        show_progress_bar=False,
    )
    return vec.astype("float32")


def retrieve_top_k(
    index: faiss.Index,
    metadata: List[Dict[str, Any]],
    query_vec: np.ndarray,
    k: int = TOP_K,
) -> List[RetrievedChunk]:
    """
    Retrieve top-K most relevant chunks.
    FAISS returns distances/scores and vector IDs.
    """
    # FAISS expects shape (n, dim) => query_vec is already (1, dim)
    scores, ids = index.search(query_vec, k)

    results: List[RetrievedChunk] = []
    for score, idx in zip(scores[0], ids[0]):
        if idx < 0:
            continue
        if idx >= len(metadata):
            continue

        m = metadata[idx]
        results.append(
            RetrievedChunk(
                score=float(score),
                doc_name=str(m.get("doc_name", "unknown")),
                source_type=str(m.get("source_type", "unknown")),
                chunk_id=int(m.get("chunk_id", 0)),
                page=m.get("page"),
                text=str(m.get("text", "")),
            )
        )
    return results


# ----------------------------
# Prompt building
# ----------------------------
def build_prompt(question: str, chunks: List[RetrievedChunk]) -> str:
    """
    Build a simple RAG prompt.
    The model is instructed to answer only using the provided context.
    """
    context_lines = []
    for i, ch in enumerate(chunks, start=1):
        src = f"{ch.doc_name}"
        if ch.page is not None:
            src += f", page {ch.page}"
        src += f", chunk {ch.chunk_id}"
        context_lines.append(f"[{i}] Source: {src}\n{ch.text}\n")

    context = "\n".join(context_lines).strip()

    prompt = f"""
You are a helpful assistant. Answer the question using ONLY the context below.
If the answer is not in the context, say: "I don't know based on the provided documents."

Question:
{question}

Context:
{context}

Answer (include short source references like [1], [2] if possible):
""".strip()

    return prompt


# ----------------------------
# Answer generation (OpenAI)
# ----------------------------
def generate_answer_openai(prompt: str) -> str:
    """
    Generate answer using OpenAI API.
    Requires: pip install openai
    Requires env var: OPENAI_API_KEY
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return (
            "OpenAI mode is selected, but OPENAI_API_KEY is not set.\n"
            "Set it and try again, or switch GEN_MODE to 'local'."
        )

    try:
        from openai import OpenAI
    except ImportError:
        return (
            "openai package is not installed.\n"
            "Install it with: pip install openai\n"
            "Or switch GEN_MODE to 'local'."
        )

    client = OpenAI(api_key=api_key)

    # Using Responses API style (newer clients support it)
    # If your openai library version is older, you may need to update.
    resp = client.responses.create(
        model=OPENAI_MODEL,
        input=prompt,
    )

    # Extract text output safely
    # Some versions expose resp.output_text directly.
    answer = getattr(resp, "output_text", None)
    if answer:
        return answer.strip()

    # Fallback parsing (in case output_text is not available)
    try:
        parts = []
        for item in resp.output:
            for c in item.content:
                if c.type == "output_text":
                    parts.append(c.text)
        return "\n".join(parts).strip() if parts else "No answer returned."
    except Exception:
        return "No answer returned (could not parse response)."


# ----------------------------
# Answer generation (Local HF model)
# ----------------------------
def generate_answer_local(prompt: str) -> str:
    """
    Generate answer using a local Hugging Face model (optional).
    This can be slower on CPU.
    Requires: pip install transformers torch
    """
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        import torch
    except ImportError:
        return (
            "Local mode requires transformers and torch.\n"
            "Install with: pip install transformers torch\n"
            "Or switch GEN_MODE to 'openai'."
        )

    tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(LOCAL_MODEL_NAME)

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=200,
            do_sample=False,
        )

    text = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    # Simple cleanup: remove prompt from output if it appears
    if text.startswith(prompt):
        text = text[len(prompt):].strip()

    return text.strip()


def answer_question(question: str) -> Tuple[str, List[RetrievedChunk], str]:
    """
    Full RAG process:
    - Load embedding model, FAISS index, metadata
    - Retrieve top-K
    - Build prompt
    - Generate answer
    Returns: (answer, retrieved_chunks, prompt)
    """
    # Load resources
    index = load_faiss_index()
    metadata = load_metadata()
    embed_model = SentenceTransformer(EMBED_MODEL_NAME)

    # Embed question
    q_vec = embed_question(embed_model, question)

    # Retrieve
    chunks = retrieve_top_k(index, metadata, q_vec, k=TOP_K)

    # Build prompt
    prompt = build_prompt(question, chunks)

    # Generate answer
    if GEN_MODE == "openai":
        answer = generate_answer_openai(prompt)
    elif GEN_MODE == "local":
        answer = generate_answer_local(prompt)
    else:
        answer = "Invalid GEN_MODE. Use 'openai' or 'local'."

    return answer, chunks, prompt


# ----------------------------
# CLI Demo
# ----------------------------
def print_retrieved(chunks: List[RetrievedChunk]) -> None:
    """Print retrieved chunks for transparency."""
    print("\n--- Retrieved Chunks ---")
    for i, ch in enumerate(chunks, start=1):
        src = f"{ch.doc_name}"
        if ch.page is not None:
            src += f", page {ch.page}"
        src += f", chunk {ch.chunk_id}"
        print(f"\n[{i}] score={ch.score:.4f} | {src}")
        print(ch.text[:400] + ("..." if len(ch.text) > 400 else ""))


def main() -> None:
    print("RAG Q&A Demo (type 'exit' to quit)")
    print(f"- Retrieval TOP_K = {TOP_K}")
    print(f"- GEN_MODE = {GEN_MODE}")
    if GEN_MODE == "openai":
        print(f"- OpenAI model = {OPENAI_MODEL}")
    elif GEN_MODE == "local":
        print(f"- Local model = {LOCAL_MODEL_NAME}")

    while True:
        question = input("\nYour question: ").strip()
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break

        answer, chunks, _ = answer_question(question)

        print("\n=== Answer ===")
        print(answer)

        # Show retrieved chunks to prove evidence
        print_retrieved(chunks)


if __name__ == "__main__":
    main()
