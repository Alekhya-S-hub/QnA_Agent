"""
chatbot.py — Construction Q&A Chatbot (vector retrieval)
=========================================================
Stateful conversational agent over construction specification documents.

Architecture:
  1. VectorRetriever  — cosine similarity search over Llama-3-8B embeddings
  2. AnswerGenerator  — GPT-4o-mini with dual summary (direct quote + plain English)
  3. Query rewriter   — GPT-4o-mini converts vague follow-ups to explicit searches
  4. Multi-query      — "Extract all X" fans out to multiple sub-queries

Usage:
    python chatbot.py <index_path> <model_path>

Example:
    python chatbot.py ./data/bid_index.json C:/models/Meta-Llama-3-8B

Commands during session:
    history  — show last 4 Q&A pairs
    cost     — show token usage and estimated cost
    reset    — clear conversation history
    quit     — exit
"""

import re
import sys
import time
from typing import List, Dict, Optional

from build_index import LlamaEmbedder
from retriever   import VectorRetriever
from answer      import AnswerGenerator


# ── Configuration ─────────────────────────────────────────────────────────────

SESSION_TIMEOUT  = 30 * 60   # 30 minutes
MAX_HISTORY_TURNS = 4        # sliding window
TOP_K_DEFAULT    = 8         # chunks per search
TOP_K_EXTRACT    = 12        # chunks for "extract all" queries
CONTEXT_MAX_CHARS = 8000     # chars passed to LLM context

REWRITE_SYSTEM = (
    "You are a query rewriter for a construction document Q&A system. "
    "Given conversation history and a new question, rewrite the question "
    "to be explicit and self-contained. "
    "If the question is already explicit, return it unchanged. "
    "Return ONLY the rewritten question, nothing else."
)

# Multi-query patterns — fan out to sub-queries for broad extraction
_EXTRACT_ALL = re.compile(
    r'\b(extract all|extract every|list all|find all|all specifications?|'
    r'all requirements?)\b',
    re.IGNORECASE
)

# PDF export redirect
_PDF_EXPORT = re.compile(
    r'\b(extract|export|save|create|generate)\b.{0,50}\b(as\s+a?\s+pdf|\.pdf|as\s+pdf)\b'
    r'|\bseparate\s+pdf\b',
    re.IGNORECASE
)

_PDF_STRIP = re.compile(
    r'\b(as\s+a?\s+pdf|\.pdf|separate\s+pdf|highlight\s+\w+.*|'
    r'organized\s+by\s+\w+.*|label\s+in\s+accordance.*)\b',
    re.IGNORECASE
)


# ── Sub-query expansion ───────────────────────────────────────────────────────

def expand_to_subqueries(question: str) -> List[str]:
    """
    For broad 'extract all X' questions, expand to multiple targeted
    sub-queries so that content spread across many pages is retrieved.

    Returns the original question plus up to 3 sub-queries.
    """
    q_lower = question.lower()

    expansions = {
        'pipe':    ["pipe specifications", "pipe material requirements", "pipe installation"],
        'valve':   ["valve specifications", "valve requirements", "valve installation"],
        'fitting': ["fitting specifications", "fitting requirements", "pipe fittings"],
        'sod':     ["sod requirements", "performance turf", "sodding installation"],
        'grass':   ["grassing requirements", "seeding specifications", "turf establishment"],
        'spare':   ["spare parts requirements", "standby equipment", "replacement parts"],
        'permit':  ["permit requirements", "environmental permits", "licenses required"],
        'test':    ["material testing requirements", "quality control testing", "inspection requirements"],
        'payment': ["pay application requirements", "progress payment", "basis of payment"],
        'measure': ["measurement and payment", "pay items", "payable items"],
        'warranty':["warranty requirements", "guarantee period", "correction period"],
    }

    subqueries = [question]
    for keyword, subs in expansions.items():
        if keyword in q_lower:
            subqueries.extend(subs)

    # Deduplicate while preserving order
    seen, result = set(), []
    for q in subqueries:
        if q not in seen:
            seen.add(q)
            result.append(q)

    return result[:4]  # original + up to 3 sub-queries


# ── Chatbot ───────────────────────────────────────────────────────────────────

class ConstructionChatbot:

    def __init__(self, index_path: str, model_path: str):
        # Load embedder (Llama-3-8B) and retriever
        self.embedder  = LlamaEmbedder(model_path)
        self.retriever = VectorRetriever(index_path, self.embedder)
        self.generator = AnswerGenerator()

        self.history:    List[Dict] = []
        self.last_active = time.time()
        self.turn_count  = 0

    # ── Session ───────────────────────────────────────────────────────────────

    def _touch(self):
        self.last_active = time.time()

    def _expired(self) -> bool:
        return (time.time() - self.last_active) > SESSION_TIMEOUT

    def reset(self):
        self.history    = []
        self.turn_count = 0
        print("\n[Session reset — history cleared]\n")

    def _windowed_history(self) -> List[Dict]:
        return self.history[-(MAX_HISTORY_TURNS * 2):]

    # ── PDF export detection ──────────────────────────────────────────────────

    def _handle_pdf(self, question: str) -> Optional[tuple]:
        if not _PDF_EXPORT.search(question):
            return None
        content_q = _PDF_STRIP.sub('', question).strip(' ,.')
        content_q = re.sub(r'\s+', ' ', content_q).strip()
        if len(content_q) < 5:
            content_q = question
        return (
            "I can't export PDFs directly, but here is the extracted content:\n",
            content_q
        )

    # ── Query rewriting ───────────────────────────────────────────────────────

    def _rewrite(self, question: str) -> str:
        """Rewrite vague follow-ups using last 2 turns of history."""
        if not self.history:
            return question

        from openai import OpenAI
        client_rw = OpenAI()

        recent = self._windowed_history()[-4:]
        history_text = "\n".join(
            f"{'User' if m['role']=='user' else 'Bot'}: {m['content'][:200]}"
            for m in recent
        )

        try:
            resp = client_rw.chat.completions.create(
                model       = "gpt-4o-mini",
                max_tokens  = 100,
                temperature = 0,
                messages    = [
                    {"role": "system", "content": REWRITE_SYSTEM},
                    {"role": "user",   "content": (
                        f"History:\n{history_text}\n\n"
                        f"Question: {question}\n\nRewritten:"
                    )}
                ]
            )
            rw = resp.choices[0].message.content.strip()
            # Track rewriter tokens in generator for cost
            self.generator.total_tokens["input"]  += resp.usage.prompt_tokens
            self.generator.total_tokens["output"] += resp.usage.completion_tokens
            return rw if rw else question
        except Exception:
            return question

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def _retrieve(self, question: str) -> List[Dict]:
        """
        Retrieve relevant chunks.
        For 'extract all X' questions, fan out to sub-queries.
        """
        if _EXTRACT_ALL.search(question):
            subqueries = expand_to_subqueries(question)
            chunks = self.retriever.search_multi(
                subqueries,
                top_k_per_q = TOP_K_EXTRACT // max(len(subqueries), 1),
                min_score   = 0.15,  # lower threshold for broad extraction
            )
            # Cap total to avoid blowing token budget
            return chunks[:TOP_K_EXTRACT]
        else:
            return self.retriever.search(question, top_k=TOP_K_DEFAULT)

    # ── Main chat ─────────────────────────────────────────────────────────────

    def chat(self, question: str) -> str:
        if self.history and self._expired():
            self.reset()
        self._touch()
        self.turn_count += 1

        # Handle PDF export requests
        pdf = self._handle_pdf(question)
        if pdf:
            prefix, content_q = pdf
            rewritten = self._rewrite(content_q)
            chunks    = self._retrieve(rewritten)
            ctx       = self.retriever.build_context(chunks, CONTEXT_MAX_CHARS)
            result    = self.generator.answer(
                rewritten, chunks, ctx, self._windowed_history()
            )
            full_answer = prefix + result["answer"]
            self._store(question, full_answer)
            return self._format(full_answer, result)

        # Rewrite follow-ups
        rewritten = self._rewrite(question)
        if rewritten.lower().strip() != question.lower().strip():
            print(f"  [Rewritten: {rewritten}]")

        # Retrieve
        chunks = self._retrieve(rewritten)

        if not chunks:
            answer = "NOT FOUND IN DOCUMENT — no relevant content retrieved for this question."
            self._store(question, answer)
            return answer

        # Build context
        ctx = self.retriever.build_context(chunks, CONTEXT_MAX_CHARS)

        # Generate answer
        result = self.generator.answer(
            rewritten, chunks, ctx, self._windowed_history()
        )

        self._store(question, result["answer"])
        return self._format(result["answer"], result)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _store(self, question: str, answer: str):
        self.history.append({"role": "user",      "content": question})
        self.history.append({"role": "assistant",  "content": answer})

    def _format(self, answer: str, result: Dict) -> str:
        tokens = result.get("tokens_used", {})
        total  = tokens.get("input", 0) + tokens.get("output", 0)
        cost   = self.generator.cost_estimate()
        if total:
            return f"{answer}\n[{total} tokens | ~${cost:.5f} total]"
        return answer

    def print_history(self):
        w = self._windowed_history()
        if not w:
            print("  [No history]")
            return
        print(f"\n  Last {len(w)//2} turn(s):\n")
        for m in w:
            role    = "You" if m["role"] == "user" else "Bot"
            content = m["content"][:200] + ("..." if len(m["content"]) > 200 else "")
            print(f"  [{role}] {content}\n")

    def session_summary(self) -> str:
        cost = self.generator.cost_estimate()
        mins = (time.time() - self.last_active) / 60
        return (
            f"\n{'='*50}\n"
            f"SESSION SUMMARY\n"
            f"{'='*50}\n"
            f"Turns          : {self.turn_count}\n"
            f"History stored : {len(self.history)//2} turns\n"
            f"Input tokens   : {self.generator.total_tokens['input']:,}\n"
            f"Output tokens  : {self.generator.total_tokens['output']:,}\n"
            f"Estimated cost : ${cost:.5f}\n"
            f"Timeout in     : {max(0, SESSION_TIMEOUT/60 - mins):.0f} min\n"
        )


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python chatbot.py <index_path> <model_path>")
        print()
        print("Example:")
        print("  python chatbot.py ./data/bid_index.json C:/models/Meta-Llama-3-8B")
        sys.exit(1)

    index_path = sys.argv[1]
    model_path = sys.argv[2]

    print("="*55)
    print(" Construction Q&A Agent")
    print("="*55)
    print(f" Index : {index_path}")
    print(f" Model : {model_path}")
    print(f" Q&A   : GPT-4o-mini")
    print()

    bot = ConstructionChatbot(index_path, model_path)

    print("\nReady. Commands: history | cost | reset | quit\n")

    while True:
        try:
            question = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print(bot.session_summary())
            break

        if not question:
            continue
        if question.lower() == "quit":
            print(bot.session_summary())
            break
        if question.lower() == "history":
            bot.print_history()
            continue
        if question.lower() == "cost":
            print(bot.session_summary())
            continue
        if question.lower() == "reset":
            bot.reset()
            continue

        answer = bot.chat(question)
        print(f"\nBot: {answer}\n")
