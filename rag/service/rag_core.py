"""Pure-Python RAG primitives — the keyless core of the service.

Mirrors js/rag-core.js so the backend and the browser demo behave identically.
No third-party dependencies here on purpose: `pytest` and CI run fully offline.
Real providers (Cohere / xAI / NVIDIA) plug in on top via providers.py.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Iterable

STOPWORDS = set(
    "a an and are as at be but by for if in into is it no not of on or such that the "
    "their then there these they this to was will with your you our we can do how what "
    "when where which who why does did has have had about from also more most any".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.sub(r"[^a-z0-9\s]", " ", (text or "").lower()).split() if t]


def _stem(t: str) -> str:
    """Very light suffix stripper so cost/costs, cover/covers, last/lasts match."""
    for suf in ("ing", "ed", "es", "s"):
        if t.endswith(suf) and len(t) - len(suf) >= 3:
            return t[: -len(suf)]
    return t


def content_tokens(text: str) -> list[str]:
    return [_stem(t) for t in tokenize(text) if t not in STOPWORDS and len(t) > 1]


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.findall(r"[^.!?]+[.!?]*", text or "") if s.strip()]


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
@dataclass
class Chunk:
    id: str
    doc_id: str
    doc_title: str
    text: str
    word_count: int


def chunk_documents(docs: list[dict], chunk_words: int = 60, overlap_words: int = 15) -> list[Chunk]:
    overlap_words = min(overlap_words, chunk_words - 1)
    chunks: list[Chunk] = []
    for doc in docs:
        sentences = split_sentences(doc["text"])
        buf: list[str] = []
        buf_words = 0
        idx = 0

        def flush():
            nonlocal buf, buf_words, idx
            if not buf:
                return
            text = " ".join(buf).strip()
            chunks.append(Chunk(f"{doc['id']}#{idx}", doc["id"], doc["title"], text, len(text.split())))
            idx += 1
            tail, tail_words = [], 0
            for s in reversed(buf):
                if tail_words >= overlap_words:
                    break
                tail.insert(0, s)
                tail_words += len(s.split())
            buf = tail
            buf_words = tail_words

        for sentence in sentences:
            w = len(sentence.split())
            if buf_words + w > chunk_words and buf:
                flush()
            buf.append(sentence)
            buf_words += w
        flush()
    return chunks


# --------------------------------------------------------------------------- #
# Lexical embedding (keyless fallback encoder)
# --------------------------------------------------------------------------- #
def _hash_token(token: str, dim: int) -> int:
    h = 0x811C9DC5
    for ch in token:
        h ^= ord(ch)
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h % dim


def hash_embed(text: str, dim: int = 256) -> list[float]:
    vec = [0.0] * dim
    for t in content_tokens(text):
        vec[_hash_token(t, dim)] += 1.0
    norm = 0.0
    for i, v in enumerate(vec):
        if v > 0:
            vec[i] = 1 + math.log(v)
        norm += vec[i] * vec[i]
    norm = math.sqrt(norm) or 1.0
    return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    n = min(len(a), len(b))
    dot = na = nb = 0.0
    for i in range(n):
        dot += a[i] * b[i]
        na += a[i] * a[i]
        nb += b[i] * b[i]
    denom = math.sqrt(na) * math.sqrt(nb)
    return dot / denom if denom else 0.0


# --------------------------------------------------------------------------- #
# Retrieve + rerank
# --------------------------------------------------------------------------- #
@dataclass
class Hit:
    index: int
    score: float
    chunk: Chunk
    rerank_score: float = 0.0
    base_score: float = 0.0
    coverage: float = 0.0


def retrieve(query_vec: list[float], chunk_vecs: list[list[float]], k: int = 4) -> list[tuple[int, float]]:
    scored = [(i, cosine(query_vec, v)) for i, v in enumerate(chunk_vecs)]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:k]


def rerank(query: str, candidates: list[Hit]) -> list[Hit]:
    """Cross-encoder stand-in (Cohere Rerank 4 replaces this): blend dense score,
    query coverage, and lexical match density into a joint relevance score."""
    q_tokens = set(content_tokens(query))
    for c in candidates:
        c_tokens = content_tokens(c.chunk.text)
        c_set = set(c_tokens)
        hits = sum(1 for q in q_tokens if q in c_set)
        coverage = hits / len(q_tokens) if q_tokens else 0.0
        density = hits / math.sqrt(len(c_tokens)) if c_tokens else 0.0
        c.base_score = c.score
        c.coverage = coverage
        c.rerank_score = 0.55 * c.score + 0.30 * coverage + 0.15 * min(density, 1.0)
    return sorted(candidates, key=lambda c: c.rerank_score, reverse=True)


# --------------------------------------------------------------------------- #
# Prompt + grounded generation
# --------------------------------------------------------------------------- #
DEFAULT_SYSTEM = (
    "You are a support assistant. Answer ONLY using the provided context. "
    "Cite sources with [n]. If the context does not contain the answer, say you don't know."
)


def assemble_prompt(question: str, contexts: list[Chunk], system: str = DEFAULT_SYSTEM) -> str:
    ctx = "\n\n".join(f"[{i + 1}] ({c.doc_title}) {c.text}" for i, c in enumerate(contexts))
    return f"{system}\n\n### Context\n{ctx}\n\n### Question\n{question}\n\n### Answer (cite sources as [n]):"


@dataclass
class Generation:
    answer: str
    citations: list[int] = field(default_factory=list)


NUMBER_WORDS = {"one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
                "eleven", "twelve", "fifteen", "twenty", "thirty", "hundred", "thousand", "dozen"}
UNIT_WORDS = {"hours", "hour", "days", "day", "months", "month", "years", "year", "minutes",
              "minute", "dollars", "dollar", "percent", "gb", "ghz", "mb", "cycles", "weeks"}


def _quantity_intent(question: str) -> bool:
    return bool(re.search(r"\bhow (long|much|many|old)\b|\bwhen\b|cost|price|duration|number", question.lower()))


def _has_quantity(sentence: str) -> bool:
    toks = set(tokenize(sentence))
    if any(re.search(r"\d", t) for t in toks):
        return True
    return bool(toks & NUMBER_WORDS) or bool(toks & UNIT_WORDS)


def generate_extractive(question: str, contexts: list[Chunk]) -> Generation:
    q_tokens = set(content_tokens(question))
    intent = _quantity_intent(question)
    scored = []
    for ci, c in enumerate(contexts):
        for s in split_sentences(c.text):
            toks = content_tokens(s)
            hits = sum(1 for t in toks if t in q_tokens)
            score = hits / math.sqrt(len(toks)) if toks else 0.0
            if intent and _has_quantity(s):
                score += 0.6  # numeric/quantity questions want the sentence with the number
            if hits > 0:
                scored.append((score, ci + 1, s))
    scored.sort(key=lambda x: x[0], reverse=True)
    picked = sorted(scored[:3], key=lambda x: x[1])
    if not picked:
        return Generation("I don't have enough information in the retrieved context to answer that.", [])
    citations = sorted({cite for _, cite, _ in picked})
    answer = " ".join(f"{s} [{cite}]" for _, cite, s in picked)
    return Generation(answer, citations)


# --------------------------------------------------------------------------- #
# Eval layer — groundedness / helpfulness / accuracy
# --------------------------------------------------------------------------- #
def _token_f1(a: Iterable[str], b: Iterable[str]) -> float:
    a, b = set(a), set(b)
    if not a or not b:
        return 0.0
    inter = len(a & b)
    p, r = inter / len(a), inter / len(b)
    return (2 * p * r) / (p + r) if (p + r) else 0.0


@dataclass
class Scorecard:
    groundedness: float
    helpfulness: float
    accuracy: float
    citations: list[int]
    per_sentence: list[dict]
    coverage: float


def eval_scores(question: str, answer: str, contexts: list[Chunk], citations: list[int],
                retrieved_scores: list[float] | None = None, gold: str | None = None) -> Scorecard:
    retrieved_scores = retrieved_scores or []
    cited_text = " ".join(contexts[c - 1].text for c in citations if 0 < c <= len(contexts))
    cited_tokens = set(content_tokens(cited_text))

    per_sentence = []
    for s in split_sentences(answer):
        toks = content_tokens(s)
        if not toks:
            per_sentence.append({"text": s, "support": 1.0, "supported": True})
            continue
        support = sum(1 for t in toks if t in cited_tokens) / len(toks)
        per_sentence.append({"text": s, "support": round(support, 2), "supported": support >= 0.5})
    groundedness = (sum(1 for s in per_sentence if s["supported"]) / len(per_sentence)) if per_sentence else 0.0

    q_tokens = content_tokens(question)
    a_tokens = content_tokens(answer)
    a_set = set(a_tokens)
    coverage = (sum(1 for t in set(q_tokens) if t in a_set) / len(set(q_tokens))) if q_tokens else 0.0
    has_cite = 1.0 if citations else 0.0
    length_adequacy = min(len(a_tokens) / 12, 1.0)
    refusal = 0.4 if re.search(r"don'?t (have|know)|not enough information", answer, re.I) else 1.0
    helpfulness = max(0.0, min(1.0, (0.5 * coverage + 0.2 * has_cite + 0.3 * length_adequacy) * refusal))

    if gold:
        accuracy = _token_f1(a_tokens, content_tokens(gold))
    elif citations and retrieved_scores:
        s = sorted(retrieved_scores)
        median = s[len(s) // 2]
        good = sum(1 for c in citations if 0 < c <= len(retrieved_scores) and retrieved_scores[c - 1] >= median)
        accuracy = good / len(citations)
    else:
        accuracy = groundedness

    return Scorecard(
        groundedness=round(groundedness, 2),
        helpfulness=round(helpfulness, 2),
        accuracy=round(accuracy, 2),
        citations=citations,
        per_sentence=per_sentence,
        coverage=round(coverage, 2),
    )
