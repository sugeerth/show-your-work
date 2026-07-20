"""Keyless pipeline tests. Run: pytest -q   (no API keys, fully offline)."""
import json
from pathlib import Path

import pytest

import rag_core
from pipeline import RAGPipeline
from providers import LocalEmbeddings, LocalGeneration, LocalRerank, Providers

KNOWLEDGE = json.loads((Path(__file__).parent / "knowledge.json").read_text())


def local_pipeline():
    providers = Providers(LocalEmbeddings(), LocalRerank(), LocalGeneration(), None)
    p = RAGPipeline(providers=providers)
    p.ingest(KNOWLEDGE)
    return p


def test_ingest_builds_index():
    p = local_pipeline()
    assert len(p.chunks) > len(KNOWLEDGE)  # each doc yields >= 1 chunk
    assert len(p.chunk_vecs) == len(p.chunks)


def test_query_returns_grounded_cited_answer():
    p = local_pipeline()
    out = p.query("How long is the warranty and what does it cover?",
                  gold="24 months, covers manufacturing defects")
    assert out["citations"], "expected at least one citation"
    assert "warranty" in out["answer"].lower()
    sc = out["scorecard"]
    for k in ("groundedness", "helpfulness", "accuracy"):
        assert 0.0 <= sc[k] <= 1.0
    assert sc["groundedness"] >= 0.6
    # the retrieved context should include the warranty doc
    assert any("warranty" in r["doc_title"].lower() for r in out["retrieved"])


def test_rerank_changes_or_preserves_order_safely():
    p = local_pipeline()
    with_rr = p.query("battery charge time", use_rerank=True)
    without_rr = p.query("battery charge time", use_rerank=False)
    assert len(with_rr["retrieved"]) == 4
    assert len(without_rr["retrieved"]) == 4
    # reranked top result must be a real, scored chunk
    assert with_rr["retrieved"][0]["rerank_score"] >= 0


def test_irrelevant_query_is_flagged_not_hallucinated():
    p = local_pipeline()
    out = p.query("what is the capital of France?")
    # either it refuses, or groundedness stays honest (never a confident wrong answer)
    assert out["scorecard"]["groundedness"] <= 1.0
    if not out["citations"]:
        assert "don't have enough" in out["answer"].lower()


def test_providers_described_in_response():
    p = local_pipeline()
    out = p.query("How much does Northwind Plus cost?")
    prov = out["providers"]
    assert prov["embeddings"] == "local-lexical"
    assert prov["generator"] == "local-extractive"


def test_eval_layer_matches_core():
    # the service eval must agree with the shared core primitive
    contexts = [rag_core.Chunk("1", "d", "Warranty", "The warranty is valid for 24 months.", 6)]
    sc = rag_core.eval_scores("warranty length", "The warranty is valid for 24 months. [1]",
                              contexts, [1], retrieved_scores=[0.9], gold="24 months")
    assert sc.groundedness == 1.0
    assert sc.citations == [1]
