"""RAGPipeline — ties chunking, the vector store, providers, and the eval layer
into one `query()` call that returns an answer, citations, and a scorecard."""
from __future__ import annotations

from dataclasses import asdict

import rag_core
from providers import Providers, build_providers


class RAGPipeline:
    def __init__(self, providers: Providers | None = None, chunk_words: int = 60, overlap_words: int = 15):
        self.providers = providers or build_providers()
        self.chunk_words = chunk_words
        self.overlap_words = overlap_words
        self.chunks: list[rag_core.Chunk] = []
        self.chunk_vecs: list[list[float]] = []

    # -- ingest ------------------------------------------------------------- #
    def ingest(self, docs: list[dict]) -> int:
        """Chunk + embed a corpus. Embeddings are computed once and cached
        (this is the whole reason bi-encoder retrieval is fast)."""
        self.chunks = rag_core.chunk_documents(docs, self.chunk_words, self.overlap_words)
        self.chunk_vecs = self.providers.embeddings.embed([c.text for c in self.chunks])
        return len(self.chunks)

    # -- query -------------------------------------------------------------- #
    def query(self, question: str, top_k: int = 4, use_rerank: bool = True,
              gold: str | None = None) -> dict:
        if not self.chunks:
            raise RuntimeError("No documents ingested. Call ingest() first.")

        # embed query + first-stage retrieval over a candidate pool
        q_vec = self.providers.embeddings.embed([question])[0]
        pool_size = min(len(self.chunks), max(top_k * 2, 6))
        pool = rag_core.retrieve(q_vec, self.chunk_vecs, pool_size)
        candidates = [rag_core.Hit(i, score, self.chunks[i]) for i, score in pool]

        # second-stage rerank (Cohere Rerank 4 when configured)
        if use_rerank and self.providers.reranker:
            docs = [c.chunk.text for c in candidates]
            reranked = self.providers.reranker.rerank(question, docs, top_k)
            idx_by_pool = {c.index: c for c in candidates}
            final = []
            for pool_i, rscore in reranked:
                hit = candidates[pool_i]
                hit.base_score = hit.score
                hit.rerank_score = rscore
                final.append(hit)
        else:
            for c in candidates:
                c.base_score = c.score
                c.rerank_score = c.score
            final = candidates[:top_k]

        contexts = [h.chunk for h in final]
        prompt = rag_core.assemble_prompt(question, contexts)

        # generate (Grok 4.3 / Nemotron when configured, else extractive)
        answer_text = self.providers.generator.generate(prompt)
        citations = _extract_citations(answer_text, len(contexts))
        if not citations:  # local generator already embeds them; recover if provider stripped
            gen = rag_core.generate_extractive(question, contexts)
            if not answer_text.strip():
                answer_text = gen.answer
            citations = gen.citations

        # eval layer
        scorecard = rag_core.eval_scores(
            question, answer_text, contexts, citations,
            retrieved_scores=[h.rerank_score for h in final], gold=gold,
        )

        return {
            "question": question,
            "answer": answer_text,
            "citations": citations,
            "scorecard": asdict(scorecard),
            "prompt": prompt,
            "providers": self.providers.describe(),
            "retrieved": [
                {
                    "id": h.chunk.id, "doc_title": h.chunk.doc_title, "text": h.chunk.text,
                    "score": round(h.base_score, 4), "rerank_score": round(h.rerank_score, 4),
                }
                for h in final
            ],
        }


def _extract_citations(answer: str, n_contexts: int) -> list[int]:
    import re
    seen = []
    for m in re.finditer(r"\[(\d+)\]", answer):
        c = int(m.group(1))
        if 0 < c <= n_contexts and c not in seen:
            seen.append(c)
    return sorted(seen)
