"""
retriever.py — Vector retrieval from JSON index
================================================
Loads the JSON index built by build_index.py and retrieves the most
relevant chunks for a question using cosine similarity.

No regex patterns. No format-specific parsers. Works on any document
because retrieval is purely semantic — the question embedding is
compared against every chunk embedding and the closest ones are returned.

Usage:
    from retriever import VectorRetriever
    r = VectorRetriever("index.json", embedder)
    results = r.search("What permits are needed?", top_k=5)
"""

import json
import re
import time
from pathlib import Path
from typing import List, Dict, Optional

import numpy as np


# ── Cosine similarity ─────────────────────────────────────────────────────────

def cosine_similarity(a: List[float], b: List[float]) -> float:
    """
    Compute cosine similarity between two vectors.
    Both vectors are expected to be L2-normalized (from LlamaEmbedder),
    so this reduces to a dot product.
    """
    va = np.array(a, dtype=np.float32)
    vb = np.array(b, dtype=np.float32)
    dot = float(np.dot(va, vb))
    # Clamp to [-1, 1] to avoid floating point artifacts
    return max(-1.0, min(1.0, dot))


# ── Retriever ─────────────────────────────────────────────────────────────────

class VectorRetriever:
    """
    Semantic retrieval over a vector index JSON file.

    Args:
        index_path: path to JSON produced by build_index.py
        embedder:   a LlamaEmbedder instance (from build_index.py)
                    used to embed queries at search time

    The index is loaded into memory once. All chunk embeddings are stored
    as numpy arrays for fast dot-product scoring.
    """

    def __init__(self, index_path: str, embedder):
        self.embedder   = embedder
        self.index_path = index_path
        self._load_index()

    def _load_index(self):
        print(f"Loading index: {self.index_path}")
        t0 = time.time()

        with open(self.index_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.source_file   = data.get("source_file", "")
        self.model_name    = data.get("model", "")
        self.total_chunks  = data.get("total_chunks", 0)
        self.chunks        = data["chunks"]

        # Pre-convert embeddings to numpy matrix for batch dot product
        self._emb_matrix = np.array(
            [c["embedding"] for c in self.chunks],
            dtype=np.float32
        )  # shape: (N_chunks, embedding_dim)

        elapsed = time.time() - t0
        print(f"Loaded {self.total_chunks:,} chunks in {elapsed:.2f}s")

    def search(self, question: str,
               top_k: int = 8,
               min_score: float = 0.2) -> List[Dict]:
        """
        Find the top-k most relevant chunks for a question.

        Args:
            question:  natural language question
            top_k:     number of chunks to return
            min_score: minimum cosine similarity threshold
                       (0.2 filters noise while keeping broad matches)

        Returns:
            List of chunk dicts sorted by relevance, each with:
              id, text, page, source_file, score
        """
        # Embed the question
        query_emb = np.array(
            self.embedder.embed_query(question),
            dtype=np.float32
        )  # shape: (embedding_dim,)

        # Batch dot product — O(N) but vectorized
        scores = self._emb_matrix @ query_emb  # shape: (N_chunks,)

        # Get top-k indices
        if len(scores) <= top_k:
            top_indices = np.argsort(scores)[::-1]
        else:
            # Partial sort — faster than full sort
            top_indices = np.argpartition(scores, -top_k)[-top_k:]
            top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        results = []
        for idx in top_indices:
            score = float(scores[idx])
            if score < min_score:
                continue
            chunk = dict(self.chunks[idx])  # copy to avoid mutation
            chunk["score"] = round(score, 4)
            # Remove embedding from result to keep response lean
            chunk.pop("embedding", None)
            results.append(chunk)

        return results

    def search_multi(self, questions: List[str],
                     top_k_per_q: int = 5,
                     min_score: float = 0.2) -> List[Dict]:
        """
        Search with multiple query formulations and merge results.
        Useful for broad questions like 'Extract all pipes, valves, fittings'
        where multiple sub-queries capture more relevant chunks.

        Returns deduplicated results sorted by best score per chunk.
        """
        seen: Dict[str, float] = {}   # chunk_id → best_score
        seen_chunks: Dict[str, Dict] = {}

        for q in questions:
            for chunk in self.search(q, top_k=top_k_per_q, min_score=min_score):
                cid = chunk["id"]
                if cid not in seen or chunk["score"] > seen[cid]:
                    seen[cid] = chunk["score"]
                    seen_chunks[cid] = chunk

        merged = sorted(seen_chunks.values(), key=lambda x: -x["score"])
        return merged[: top_k_per_q * len(questions)]

    def build_context(self, chunks: List[Dict], max_chars: int = 8000) -> str:
        """
        Build a context string from retrieved chunks for the LLM.
        Chunks are formatted with page citations and separated by dividers.
        Total character length is capped at max_chars.
        """
        parts  = []
        total  = 0

        for chunk in chunks:
            header = f"[Page {chunk['page']}]"
            text   = chunk["text"]
            block  = f"{header}\n{text}"
            block_len = len(block)

            if total + block_len > max_chars:
                # Add partial block if there is still room
                remaining = max_chars - total
                if remaining > 200:
                    parts.append(block[:remaining] + "...")
                break

            parts.append(block)
            total += block_len + 2   # +2 for the separator

        return "\n\n---\n\n".join(parts)


# ── Standalone test ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    from build_index import LlamaEmbedder

    if len(sys.argv) < 4:
        print("Usage: python retriever.py <index.json> <model_path> <question>")
        sys.exit(1)

    index_path = sys.argv[1]
    model_path = sys.argv[2]
    question   = sys.argv[3]

    embedder  = LlamaEmbedder(model_path)
    retriever = VectorRetriever(index_path, embedder)

    print(f"\nSearching: {question!r}\n")
    results = retriever.search(question, top_k=5)

    for i, r in enumerate(results, 1):
        print(f"  [{i}] score={r['score']:.4f} | p.{r['page']} | {r['text'][:120]}...")
