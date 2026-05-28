"""
build_index.py — PDF to vector index using Llama-3-8B embeddings
=================================================================
Replaces extract.py + section_index.py with a single pipeline:

  PDF → paragraph chunks → Llama-3-8B embeddings → JSON index

The JSON index stores every chunk with its embedding vector so any
question can be answered via cosine similarity — no regex patterns,
no format-specific parsers, works on any construction document.

Usage:
    python build_index.py <pdf_path> <model_path> [output_path]

Example:
    python build_index.py specs.pdf C:/models/Meta-Llama-3-8B index.json

Requirements:
    pip install torch transformers pymupdf tqdm

Notes:
    - Llama-3-8B needs ~16GB RAM at float16 (GPU) or ~32GB at float32 (CPU)
    - CPU indexing is slow (~2–5 sec/batch). Use GPU if available.
    - Output JSON is typically 50–150MB for a 1,000-page document.
    - Later migration: replace save_index/load_index with MongoDB calls.
"""

import json
import re
import sys
import os
import time
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import torch
import numpy as np

try:
    import pymupdf as fitz
except ImportError:
    import fitz

try:
    from transformers import AutoTokenizer, AutoModel
    TRANSFORMERS_OK = True
except ImportError:
    TRANSFORMERS_OK = False
    print("ERROR: transformers not installed. Run: pip install transformers")
    sys.exit(1)

try:
    from tqdm import tqdm
    TQDM_OK = True
except ImportError:
    TQDM_OK = False
    def tqdm(iterable, **kwargs):
        desc = kwargs.get('desc', '')
        total = kwargs.get('total', 0)
        for i, item in enumerate(iterable):
            if total:
                pct = int(100 * i / total)
                print(f"\r{desc}: {pct}%", end='', flush=True)
            yield item
        print()


# ── Configuration ─────────────────────────────────────────────────────────────

MAX_TOKENS_PER_CHUNK  = 400    # max tokens per chunk sent to Llama
OVERLAP_SENTENCES     = 1      # sentences shared between consecutive chunks
BATCH_SIZE            = 4      # chunks per embedding batch (reduce if OOM)
MIN_CHUNK_CHARS       = 80     # discard chunks shorter than this
EMBEDDING_DIM         = 4096   # Llama-3-8B hidden size

FOOTER_PATTERN = re.compile(
    r'(Page\s+\d+\s+of\s+\d+|Return to Table|Updated-|Approved by:|'
    r'^\s*\d{1,4}\s*$)',
    re.MULTILINE | re.IGNORECASE
)
DOTTED_LEADER = re.compile(r'\.{4,}')


# ── PDF extraction ─────────────────────────────────────────────────────────────

def extract_pages(pdf_path: str) -> List[Dict]:
    """
    Extract text from every page of the PDF preserving reading order.
    Returns list of {page_number, text}.
    """
    doc    = fitz.open(pdf_path)
    pages  = []
    for i in range(len(doc)):
        text = doc[i].get_text("text", sort=True)
        # Remove footers and dotted leaders (TOC lines)
        clean_lines = []
        for line in text.split('\n'):
            if DOTTED_LEADER.search(line):
                continue
            if FOOTER_PATTERN.search(line):
                continue
            clean_lines.append(line)
        clean_text = '\n'.join(clean_lines).strip()
        if clean_text:
            pages.append({"page_number": i + 1, "text": clean_text})
    doc.close()
    print(f"Extracted {len(pages)} pages from {Path(pdf_path).name}")
    return pages


# ── Chunking ───────────────────────────────────────────────────────────────────

def split_into_sentences(text: str) -> List[str]:
    """Split text into sentences using a simple boundary regex."""
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sentences if s.strip()]


def paragraph_chunks(pages: List[Dict],
                     max_tokens: int = MAX_TOKENS_PER_CHUNK,
                     overlap: int = OVERLAP_SENTENCES) -> List[Dict]:
    """
    Split pages into paragraph-level chunks with sentence overlap.

    Strategy:
      1. Split each page on blank lines → raw paragraphs
      2. Drop short/noisy paragraphs (< MIN_CHUNK_CHARS chars)
      3. Split long paragraphs at sentence boundaries if > max_tokens
      4. Add `overlap` sentences from previous chunk to start of next

    Each chunk gets:
      - id:          unique string "chunk_0001"
      - text:        the chunk text (may include overlap prefix)
      - page:        page number in original PDF
      - source_file: basename of the PDF

    Returns list of chunk dicts (no embeddings yet).
    """
    chunks = []
    prev_sentences: List[str] = []  # overlap buffer

    for page in pages:
        page_num   = page["page_number"]
        page_text  = page["text"]

        # Split on one or more blank lines
        raw_blocks = re.split(r'\n\s*\n', page_text)

        for block in raw_blocks:
            block = block.strip()

            # Drop noise
            if len(block) < MIN_CHUNK_CHARS:
                prev_sentences = []
                continue

            # Estimate token count (words × 1.3 is a rough heuristic for English)
            word_count = len(block.split())
            est_tokens = int(word_count * 1.3)

            if est_tokens <= max_tokens:
                # Chunk fits as-is — prepend overlap
                sentences  = split_into_sentences(block)
                overlap_text = ' '.join(prev_sentences[-overlap:]) if prev_sentences else ''
                full_text    = (overlap_text + ' ' + block).strip() if overlap_text else block

                chunks.append({
                    "id":    f"chunk_{len(chunks)+1:05d}",
                    "text":  full_text,
                    "page":  page_num,
                })
                prev_sentences = sentences

            else:
                # Long paragraph — split at sentence boundaries
                sentences    = split_into_sentences(block)
                current_sents: List[str] = []
                current_tokens = 0

                for sent in sentences:
                    sent_tokens = int(len(sent.split()) * 1.3)

                    if current_tokens + sent_tokens > max_tokens and current_sents:
                        # Flush current chunk
                        overlap_text = ' '.join(prev_sentences[-overlap:]) if prev_sentences else ''
                        chunk_text   = ' '.join(current_sents)
                        full_text    = (overlap_text + ' ' + chunk_text).strip() if overlap_text else chunk_text

                        chunks.append({
                            "id":    f"chunk_{len(chunks)+1:05d}",
                            "text":  full_text,
                            "page":  page_num,
                        })
                        prev_sentences = current_sents[-overlap:]
                        current_sents  = [sent]
                        current_tokens = sent_tokens
                    else:
                        current_sents.append(sent)
                        current_tokens += sent_tokens

                if current_sents:
                    overlap_text = ' '.join(prev_sentences[-overlap:]) if prev_sentences else ''
                    chunk_text   = ' '.join(current_sents)
                    full_text    = (overlap_text + ' ' + chunk_text).strip() if overlap_text else chunk_text
                    chunks.append({
                        "id":    f"chunk_{len(chunks)+1:05d}",
                        "text":  full_text,
                        "page":  page_num,
                    })
                    prev_sentences = current_sents[-overlap:]

    print(f"Created {len(chunks):,} chunks (avg {sum(len(c['text'].split()) for c in chunks)//max(len(chunks),1)} words/chunk)")
    return chunks


# ── Llama-3-8B embedder ────────────────────────────────────────────────────────

class LlamaEmbedder:
    """
    Generates dense vector embeddings from Llama-3-8B.

    Uses mean pooling over the last hidden state with attention mask weighting.
    Embeddings are L2-normalized so cosine similarity = dot product.

    Args:
        model_path: local path to the HuggingFace safetensors folder
                    e.g. "C:/models/Meta-Llama-3-8B"
        device:     "cuda", "mps", or "cpu" (auto-detected if None)
        dtype:      torch.float16 (GPU) or torch.float32 (CPU)
    """

    def __init__(self, model_path: str,
                 device: Optional[str] = None,
                 dtype: Optional[torch.dtype] = None):

        print(f"Loading Llama-3-8B tokenizer from: {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=True,
        )
        # Llama-3 has no pad token by default — use EOS
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Auto-detect device
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device

        # Use float16 on GPU to halve memory usage, float32 on CPU
        if dtype is None:
            dtype = torch.float16 if device != "cpu" else torch.float32
        self.dtype = dtype

        print(f"Loading Llama-3-8B model on {device} ({dtype})")
        print("This may take 1–3 minutes...")
        t0 = time.time()

        # In LlamaEmbedder.__init__, replace the AutoModel.from_pretrained block with:
        if device == "cuda":
            self.model = AutoModel.from_pretrained(
                model_path,
                torch_dtype=dtype,
                device_map="auto",  # handles 4 shards automatically
                local_files_only=True,
            )
        else:
            # CPU — load at float32, shard by shard
            self.model = AutoModel.from_pretrained(
                model_path,
                torch_dtype=torch.float32,
                device_map="cpu",
                local_files_only=True,
            )

        self.model.eval()
        elapsed = time.time() - t0
        print(f"Model loaded in {elapsed:.1f}s")

    def embed(self, texts: List[str],
              batch_size: int = BATCH_SIZE) -> List[List[float]]:
        """
        Embed a list of texts. Returns list of float lists (normalized).

        Args:
            texts:      list of strings to embed
            batch_size: number of texts per forward pass
                        (reduce to 1-2 if running out of GPU/RAM)
        """
        all_embeddings = []
        iterator = range(0, len(texts), batch_size)
        if TQDM_OK:
            iterator = tqdm(iterator, desc="Embedding", total=len(texts)//batch_size + 1)

        for i in iterator:
            batch = texts[i: i + batch_size]
            inputs = self.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_TOKENS_PER_CHUNK,
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model(**inputs, output_hidden_states=False)

            # Mean pool last hidden state, weighted by attention mask
            hidden = outputs.last_hidden_state            # (B, T, D)
            mask   = inputs["attention_mask"]             # (B, T)
            mask_f = mask.unsqueeze(-1).float()           # (B, T, 1)
            summed = (hidden.float() * mask_f).sum(dim=1) # (B, D)
            counts = mask_f.sum(dim=1)                    # (B, 1)
            mean   = summed / counts                      # (B, D)

            # L2 normalize
            norm   = torch.nn.functional.normalize(mean, p=2, dim=-1)
            all_embeddings.extend(norm.cpu().tolist())

        return all_embeddings

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query string."""
        return self.embed([text], batch_size=1)[0]


# ── Index builder ─────────────────────────────────────────────────────────────

def build_index(pdf_path: str,
                model_path: str,
                output_path: str,
                batch_size: int = BATCH_SIZE) -> Dict:
    """
    Full pipeline: PDF → chunks → embeddings → JSON index.

    Args:
        pdf_path:    path to the PDF
        model_path:  path to Llama-3-8B folder (safetensors)
        output_path: where to save the JSON index
        batch_size:  embedding batch size (reduce if OOM)

    Returns:
        The index dict (also saved to output_path).
    """
    source_file = Path(pdf_path).name
    print(f"\n{'='*60}")
    print(f"Building index for: {source_file}")
    print(f"{'='*60}\n")

    # Step 1: Extract pages
    pages = extract_pages(pdf_path)

    # Step 2: Chunk
    chunks = paragraph_chunks(pages)
    chunk_texts = [c["text"] for c in chunks]

    # Step 3: Load Llama and embed
    embedder = LlamaEmbedder(model_path)
    print(f"\nEmbedding {len(chunks):,} chunks (batch_size={batch_size})...")
    t0 = time.time()
    embeddings = embedder.embed(chunk_texts, batch_size=batch_size)
    elapsed = time.time() - t0
    print(f"Embedding complete: {elapsed:.1f}s ({elapsed/len(chunks):.2f}s/chunk)")

    # Step 4: Attach embeddings to chunks
    for chunk, emb in zip(chunks, embeddings):
        chunk["embedding"]   = emb
        chunk["source_file"] = source_file

    # Step 5: Assemble index
    index = {
        "source_file":   source_file,
        "model":         Path(model_path).name,
        "embedding_dim": len(embeddings[0]) if embeddings else EMBEDDING_DIM,
        "created_at":    datetime.utcnow().isoformat(),
        "total_pages":   max(c["page"] for c in chunks) if chunks else 0,
        "total_chunks":  len(chunks),
        "chunks":        chunks,
    }

    # Step 6: Save
    print(f"\nSaving index to: {output_path}")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False)

    size_mb = os.path.getsize(output_path) / 1_048_576
    print(f"Index saved: {size_mb:.1f} MB, {len(chunks):,} chunks")
    return index


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python build_index.py <pdf_path> <model_path> [output_path]")
        print()
        print("Examples:")
        print("  python build_index.py specs.pdf C:/models/Meta-Llama-3-8B index.json")
        print("  python build_index.py bid.pdf /home/user/llama3 ./data/bid_index.json")
        sys.exit(1)

    pdf_path   = sys.argv[1]
    model_path = sys.argv[2]
    out_path   = sys.argv[3] if len(sys.argv) > 3 else \
                 str(Path(sys.argv[1]).stem) + "_index.json"

    index = build_index(pdf_path, model_path, out_path)

    print(f"\n{'='*60}")
    print("INDEX SUMMARY")
    print(f"{'='*60}")
    print(f"Source     : {index['source_file']}")
    print(f"Model      : {index['model']}")
    print(f"Pages      : {index['total_pages']}")
    print(f"Chunks     : {index['total_chunks']:,}")
    print(f"Emb dim    : {index['embedding_dim']}")
    print(f"Output     : {out_path}")
    print()
    print("Sample chunks:")
    for c in index["chunks"][:3]:
        print(f"  {c['id']} | p.{c['page']} | {c['text'][:80]}...")
