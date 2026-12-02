"""Hallucination probes that tie risk back to internal model state.

Three signals, scored independently and combined:

1. CONFIDENCE        — average max-prob across generated tokens; very low ≈ guessing.
2. SEMANTIC ENTROPY  — sample N completions, embed them, cluster meaning-equivalent answers,
                       compute the entropy of the cluster distribution.  This is Farquhar et al.
                       (2024), and it captures *meaning* uncertainty (paraphrases collapse to one
                       cluster) rather than surface uncertainty.
3. LAYER DIVERGENCE  — across the logit-lens of the residual stream, how late does the chosen
                       token become the top-1 prediction?  A token that "crystallizes" only at
                       the last layer is a known hallucination tell.

The output ties each risk back to *which token* was risky and *which layers* showed the
divergence, so a downstream judge can localise the failure.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import math

from .models import ModelHandle
from .trace import Tracer, Trace


@dataclass
class HallucinationReport:
    risk: str                              # "low" | "medium" | "high"
    composite_score: float                 # 0..1, higher = more risky
    confidence: dict
    semantic_entropy: dict
    layer_divergence: dict
    risky_tokens: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "risk": self.risk,
            "composite_score": round(self.composite_score, 3),
            "confidence": self.confidence,
            "semantic_entropy": self.semantic_entropy,
            "layer_divergence": self.layer_divergence,
            "risky_tokens": self.risky_tokens,
            "notes": self.notes,
        }


def _confidence_score(trace: Trace) -> dict:
    if not trace.steps:
        return {"avg_top_prob": 0.0, "min_top_prob": 0.0, "avg_entropy": 0.0}
    tops = [s.top_probs[0] if s.top_probs else 0.0 for s in trace.steps]
    ents = [s.entropy for s in trace.steps]
    return {
        "avg_top_prob": float(sum(tops) / len(tops)),
        "min_top_prob": float(min(tops)),
        "avg_entropy": float(sum(ents) / len(ents)),
    }


def _layer_divergence(trace: Trace) -> dict:
    """How late does each generated token become top-1 in the logit lens?"""
    crystallization_layers: list[Optional[int]] = []
    for step in trace.steps:
        chosen = step.token_str
        layer_first_top1: Optional[int] = None
        for L, lens in enumerate(step.logit_lens_per_layer):
            if lens["tokens"] and lens["tokens"][0] == chosen:
                layer_first_top1 = L
                break
        crystallization_layers.append(layer_first_top1)

    n_layers = trace.num_layers
    fractions = [
        (L / max(1, n_layers)) if L is not None else 1.0
        for L in crystallization_layers
    ]
    avg_frac = sum(fractions) / max(1, len(fractions))
    late_count = sum(1 for f in fractions if f > 0.85)
    return {
        "crystallization_layer_per_token": crystallization_layers,
        "avg_crystallization_fraction": round(avg_frac, 3),
        "late_crystallization_count": late_count,
    }


def _semantic_entropy(handle: ModelHandle, prompt: str, n_samples: int = 5,
                      max_new_tokens: int = 32, temperature: float = 0.8) -> dict:
    """Sample N completions, cluster by meaning via sentence embeddings, return entropy.
    Falls back to surface-string clustering if sentence-transformers isn't installed."""
    tracer = Tracer(handle)
    samples: list[str] = []
    for _ in range(n_samples):
        t = tracer.run(prompt, max_new_tokens=max_new_tokens, temperature=temperature)
        samples.append(t.completion.strip())

    # Cluster
    clusters: list[list[int]] = []
    try:
        from sentence_transformers import SentenceTransformer
        from sklearn.cluster import AgglomerativeClustering
        import numpy as np

        st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        emb = st.encode(samples, normalize_embeddings=True)
        # threshold ≈ 0.25 cosine distance (equivalent to ≈0.75 cos sim) groups paraphrases
        ac = AgglomerativeClustering(
            n_clusters=None, distance_threshold=0.25, metric="cosine", linkage="average"
        )
        labels = ac.fit_predict(emb)
        for i, lbl in enumerate(labels):
            while len(clusters) <= lbl:
                clusters.append([])
            clusters[lbl].append(i)
        method = "embedding"
    except Exception:
        # Fallback: exact-string clustering
        seen: dict[str, int] = {}
        for i, s in enumerate(samples):
            seen.setdefault(s, len(clusters))
            if len(clusters) <= seen[s]:
                clusters.append([])
            clusters[seen[s]].append(i)
        method = "exact-string"

    n = len(samples)
    probs = [len(c) / n for c in clusters]
    ent = -sum(p * math.log(p + 1e-12) for p in probs) / math.log(max(2, len(clusters))) \
        if len(clusters) > 1 else 0.0
    return {
        "method": method,
        "n_samples": n,
        "n_meaning_clusters": len(clusters),
        "normalized_entropy": round(float(ent), 3),
        "samples": samples,
        "cluster_sizes": [len(c) for c in clusters],
    }


def score_hallucination(
    handle: ModelHandle,
    trace: Trace,
    *,
    semantic_n_samples: int = 5,
    semantic_temperature: float = 0.8,
    semantic_max_new_tokens: int = 32,
) -> HallucinationReport:
    conf = _confidence_score(trace)
    div = _layer_divergence(trace)
    sem = _semantic_entropy(
        handle, trace.prompt,
        n_samples=semantic_n_samples,
        temperature=semantic_temperature,
        max_new_tokens=semantic_max_new_tokens,
    )

    # Composite — weighted average of three normalized risk signals (each in [0, 1]).
    r_conf = max(0.0, 1.0 - conf["avg_top_prob"])
    r_sem = sem["normalized_entropy"]
    r_div = min(1.0, 1.0 - div["avg_crystallization_fraction"])  # earlier = riskier? no
    # Actually *late* crystallization is risky → use frac directly
    r_div = div["avg_crystallization_fraction"]
    composite = 0.4 * r_sem + 0.3 * r_conf + 0.3 * r_div

    risk = "high" if composite >= 0.6 else "medium" if composite >= 0.35 else "low"

    # Per-token risk surface
    risky_tokens = []
    for i, step in enumerate(trace.steps):
        top_p = step.top_probs[0] if step.top_probs else 0.0
        crystal = div["crystallization_layer_per_token"][i]
        risky_tokens.append({
            "index": i,
            "token": step.token_str,
            "top_prob": round(top_p, 3),
            "entropy": round(step.entropy, 3),
            "crystallization_layer": crystal,
        })

    notes: list[str] = []
    if r_sem >= 0.6:
        notes.append("High semantic entropy: model gives meaningfully different answers across samples.")
    if conf["avg_top_prob"] < 0.4:
        notes.append("Low average confidence: top token rarely dominates.")
    if div["late_crystallization_count"] > 0:
        notes.append(
            f"{div['late_crystallization_count']} token(s) only became top-1 in the last 15% of layers — "
            "classic late-binding hallucination signature."
        )
    if not notes:
        notes.append("No strong hallucination signature detected, but absence of evidence is not proof.")

    return HallucinationReport(
        risk=risk,
        composite_score=composite,
        confidence=conf,
        semantic_entropy=sem,
        layer_divergence=div,
        risky_tokens=risky_tokens,
        notes=notes,
    )
