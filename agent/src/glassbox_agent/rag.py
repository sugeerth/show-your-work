"""Retrieve-then-rerank RAG over a small in-memory corpus.

Two transparent stages — the "glass box" of retrieval:

1. **Retrieve** (cheap, high recall): term-frequency dot product over the whole
   corpus, keep the top-N candidates.
2. **Rerank** (expensive, high precision): re-score the candidates with a
   richer signal — query-term coverage plus a proximity bonus for terms that
   appear close together — and keep the top-k.

Every returned evidence item carries *both* scores so a reviewer can see how
reranking changed the ordering. No external models or network required.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

_WORD = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _WORD.findall(text.lower())


@dataclass
class Doc:
    source: str
    title: str
    text: str
    _toks: list[str] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        self._toks = _tokens(self.text)


class RagIndex:
    def __init__(self, docs: list[Doc], retrieve_n: int = 6, rerank_k: int = 3):
        self.docs = docs
        self.retrieve_n = retrieve_n
        self.rerank_k = rerank_k

    # --- stage 1 -----------------------------------------------------------
    def _retrieve(self, q_terms: list[str]) -> list[tuple[Doc, float]]:
        scored = []
        for d in self.docs:
            tf = 0
            for t in q_terms:
                tf += d._toks.count(t)
            if tf:
                score = tf / math.sqrt(len(d._toks) or 1)
                scored.append((d, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[: self.retrieve_n]

    # --- stage 2 -----------------------------------------------------------
    @staticmethod
    def _proximity(d: Doc, q_terms: set[str]) -> float:
        positions = [i for i, tok in enumerate(d._toks) if tok in q_terms]
        if len(positions) < 2:
            return 0.0
        window = max(positions) - min(positions) + 1
        return len(set(positions)) / window  # tighter cluster -> higher

    def _rerank(self, cands: list[tuple[Doc, float]],
                q_terms: list[str]) -> list[dict[str, Any]]:
        q_set = set(q_terms)
        out = []
        for d, retrieve_score in cands:
            present = {t for t in q_set if t in d._toks}
            coverage = len(present) / (len(q_set) or 1)
            proximity = self._proximity(d, q_set)
            rerank_score = round(0.7 * coverage + 0.3 * proximity, 4)
            out.append({
                "source": d.source,
                "title": d.title,
                "text": d.text,
                "retrieve_score": round(retrieve_score, 4),
                "rerank_score": rerank_score,
                "coverage": round(coverage, 3),
            })
        out.sort(key=lambda e: e["rerank_score"], reverse=True)
        return out[: self.rerank_k]

    def search(self, query: str) -> list[dict[str, Any]]:
        q_terms = _tokens(query)
        candidates = self._retrieve(q_terms)
        if not candidates:
            return []
        return self._rerank(candidates, q_terms)


# --- default corpus: the project's own design themes (self-contained) -------

DEFAULT_DOCS = [
    Doc("S1", "Single strong agent by default",
        "A single strong agent should be the default architecture. Multi-agent "
        "systems add a coordination tax and only pay off when subtasks are truly "
        "independent and can run in parallel. Escalate to multi-agent deliberately, "
        "not reflexively."),
    Doc("S2", "The coordination tax",
        "The coordination tax is the extra tokens, latency, and failure surface "
        "introduced when multiple agents must communicate. Empirically it can be "
        "many times the cost of a single agent doing the same work, so measure it "
        "before adopting a multi-agent design."),
    Doc("S3", "Retrieve then rerank",
        "Retrieve-then-rerank splits search into a cheap high-recall retrieval "
        "stage and an expensive high-precision reranking stage. The reranker "
        "reorders candidates using coverage and proximity so the most grounded "
        "evidence surfaces first."),
    Doc("S4", "Glass-box evaluation",
        "Glass-box evaluation attaches a per-response scorecard measuring whether "
        "the answer is grounded, helpful, and accurate, alongside a full trace of "
        "every node, tool call, and retrieval score so decisions are auditable."),
    Doc("S5", "Human in the loop escalation",
        "High-impact or low-confidence actions escalate to a human. The graph "
        "pauses at an interrupt, presents the pending action and its evidence, and "
        "resumes only after an explicit approve or deny decision."),
    Doc("S6", "Structured tool calls",
        "Structured tool calls constrain the model to emit arguments that validate "
        "against a schema. Constrained decoding turns free-form text into typed, "
        "checkable actions and rejects malformed calls before any side effect."),
]


def default_index() -> RagIndex:
    return RagIndex(list(DEFAULT_DOCS))
