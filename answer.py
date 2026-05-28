"""
answer.py — GPT-4o-mini answer generation with dual summary
============================================================
Receives retrieved chunks from VectorRetriever and generates a
grounded answer using GPT-4o-mini.

Every answer has two parts:
  DIRECT QUOTE   — verbatim sentence(s) from the document (extractive)
  PLAIN ENGLISH  — plain language restatement (abstractive)

The LLM is strictly constrained to the provided context — it cannot
draw on outside knowledge. If the answer is not in the context, it
returns NOT FOUND IN DOCUMENT.

Usage:
    from answer import AnswerGenerator
    gen = AnswerGenerator()
    response = gen.answer("What permits are needed?", chunks)
"""

import re
from typing import Dict, List, Optional
from openai import OpenAI

client = OpenAI()


# ── System prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a construction document assistant.
Your only job is to answer questions using the provided document excerpts.

FORMAT — always structure your answer in two clearly labeled parts:

DIRECT QUOTE:
Copy the most relevant sentence(s) verbatim from the excerpts.
Preserve exact contractual wording (shall, must, may, if required).
Include the page number in brackets, e.g. [Page 45].

PLAIN ENGLISH:
Restate the answer in plain language a project engineer can act on immediately.
No legal language. Maximum three sentences.

STRICT RULES:
1. Answer ONLY from the provided excerpts. Never use outside knowledge.
2. DIRECT QUOTE must be verbatim — never paraphrase the quote itself.
3. If the answer spans multiple sections, quote the most specific one.
4. If the answer is not in the excerpts, respond exactly:
   NOT FOUND IN DOCUMENT
5. Do not speculate or add information not present in the text."""


# ── Extractive sentence picker ────────────────────────────────────────────────

_STOPWORDS = {
    'what','are','the','is','in','all','any','this','for','with','that',
    'have','has','which','when','where','who','how','does','do','be','to',
    'of','and','or','on','at','by','from','not','but','an','a','it','its',
    'if','as','will','shall','may','been','them','they','we','our','your',
    'was','were','their','there','then','than','into','about','over',
    'also','each','per','can','said','such','extract','list','find','show',
}


def _split_sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if len(s.strip()) > 10]


def extract_best_sentences(chunks: List[Dict],
                           question: str,
                           max_sentences: int = 3) -> str:
    """
    Pick the most relevant verbatim sentences from retrieved chunks.

    Uses 5-character prefix matching to handle plurals/gerunds.
    Returns a string of the top-scoring sentences for use as the
    DIRECT QUOTE hint passed to the LLM.
    """
    q_tokens = {
        t for t in re.findall(r'\b[a-zA-Z]{4,}\b', question.lower())
        if t not in _STOPWORDS
    }

    if not q_tokens:
        return ""

    scored: List[tuple] = []

    for chunk in chunks[:6]:
        for sent in _split_sentences(chunk.get("text", "")):
            s_tokens = set(re.findall(r'\b[a-zA-Z]{4,}\b', sent.lower()))
            score    = sum(
                1 for qt in q_tokens
                if any(qt[:5] == st[:5] for st in s_tokens)
            )
            if score > 0:
                page = chunk.get("page", "?")
                scored.append((score, sent, page))

    if not scored:
        return ""

    scored.sort(key=lambda x: -x[0])
    seen, selected = set(), []
    for _, sent, page in scored:
        if sent not in seen:
            seen.add(sent)
            selected.append(f"{sent} [Page {page}]")
        if len(selected) >= max_sentences:
            break

    return " ".join(selected)


# ── Answer generator ──────────────────────────────────────────────────────────

class AnswerGenerator:
    """
    Generates grounded dual-summary answers using GPT-4o-mini.

    Args:
        model:      OpenAI model name (default gpt-4o-mini)
        max_tokens: maximum tokens in the answer
    """

    def __init__(self,
                 model: str = "gpt-4o-mini",
                 max_tokens: int = 1024):
        self.model      = model
        self.max_tokens = max_tokens
        self.total_tokens = {"input": 0, "output": 0}

    def answer(self,
               question: str,
               chunks: List[Dict],
               context_str: str,
               history: Optional[List[Dict]] = None) -> Dict:
        """
        Generate a grounded answer from retrieved chunks.

        Args:
            question:    the user's question
            chunks:      retrieved chunk dicts (from VectorRetriever.search)
            context_str: pre-built context string (from VectorRetriever.build_context)
            history:     optional conversation history for follow-up questions
                         list of {"role": "user"/"assistant", "content": "..."}

        Returns:
            {
              "answer":      str,
              "extractive":  str (the direct quote sentences),
              "answered":    bool,
              "tokens_used": {"input": int, "output": int}
            }
        """
        if not chunks:
            return {
                "answer":      "NOT FOUND IN DOCUMENT — no relevant sections retrieved.",
                "extractive":  "",
                "answered":    False,
                "tokens_used": {"input": 0, "output": 0},
            }

        # Pre-extract best verbatim sentences as hint for DIRECT QUOTE
        extractive_hint = extract_best_sentences(chunks, question)
        hint_text = (
            f"\nMost relevant verbatim sentences (use for DIRECT QUOTE):\n"
            f"{extractive_hint}\n"
        ) if extractive_hint else ""

        user_content = (
            f"Document excerpts:\n\n{context_str}"
            f"{hint_text}\n"
            f"Question: {question}"
        )

        # Build messages with optional history
        messages = []
        if history:
            messages.extend(history[-(8):])  # last 4 turns
        messages.append({"role": "user", "content": user_content})

        response = client.chat.completions.create(
            model      = self.model,
            max_tokens = self.max_tokens,
            messages   = [{"role": "system", "content": SYSTEM_PROMPT}] + messages
        )

        raw    = response.choices[0].message.content.strip()
        tokens = {
            "input":  response.usage.prompt_tokens,
            "output": response.usage.completion_tokens,
        }
        self.total_tokens["input"]  += tokens["input"]
        self.total_tokens["output"] += tokens["output"]

        answered  = "NOT FOUND IN DOCUMENT" not in raw.upper()

        return {
            "answer":      raw,
            "extractive":  extractive_hint,
            "answered":    answered,
            "tokens_used": tokens,
        }

    def cost_estimate(self) -> float:
        """Estimated total cost based on tokens used."""
        return (
            self.total_tokens["input"]  * 0.15  / 1_000_000 +
            self.total_tokens["output"] * 0.60  / 1_000_000
        )
