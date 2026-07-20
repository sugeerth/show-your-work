from glassbox_agent import default_index as _default_index


def test_retrieve_then_rerank_returns_scored_evidence():
    idx = _default_index()
    hits = idx.search("coordination tax multi-agent cost")
    assert hits, "expected at least one hit"
    # both stage scores are exposed (glass box)
    for h in hits:
        assert "retrieve_score" in h and "rerank_score" in h
        assert 0.0 <= h["rerank_score"] <= 1.0
    # results are ordered by rerank score, not raw retrieval score
    scores = [h["rerank_score"] for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_top_result_is_relevant():
    idx = _default_index()
    hits = idx.search("retrieve then rerank precision recall stages")
    assert hits[0]["source"] == "S3"


def test_no_hits_returns_empty():
    idx = _default_index()
    assert idx.search("zzzzz qqqqq") == []
