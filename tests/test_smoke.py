"""Smoke tests on gpt2 (small enough to run on a laptop in seconds).

Skipped unless transformers + torch are installed.
"""
from __future__ import annotations

import importlib

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def handle():
    from interpretabile.models import load_model
    return load_model("gpt2", device="cpu", dtype="float32")


def test_trace_shapes(handle):
    from interpretabile.trace import Tracer
    t = Tracer(handle).run("The capital of France is", max_new_tokens=3, temperature=0.0)
    assert len(t.steps) <= 3 and len(t.steps) >= 1
    s = t.steps[0]
    assert len(s.residual_per_layer) == handle.num_layers + 1
    assert len(s.attention_to_context) == handle.num_layers
    assert len(s.mlp_activation_per_layer) == handle.num_layers
    assert len(s.logit_lens_per_layer) == handle.num_layers + 1
    assert s.token_str
    assert 0.0 <= s.entropy < 20.0


def test_attribution(handle):
    from interpretabile.attribution import attribution_summary
    from interpretabile.trace import Tracer
    t = Tracer(handle).run("2 + 2 =", max_new_tokens=2)
    a = attribution_summary(handle, t, step_idx=-1, k=4)
    assert "top_mlp_neurons" in a
    assert "top_heads" in a
    assert "lens_path" in a
    assert len(a["top_mlp_neurons"]) <= 4


def test_hallucination_runs(handle):
    from interpretabile.hallucination import score_hallucination
    from interpretabile.trace import Tracer
    t = Tracer(handle).run("The shape of a triangle is", max_new_tokens=4)
    rep = score_hallucination(handle, t, semantic_n_samples=2, semantic_max_new_tokens=4)
    assert rep.risk in {"low", "medium", "high"}
    assert 0.0 <= rep.composite_score <= 1.0


def test_orchestrator_no_council(handle):
    from interpretabile.agent import Orchestrator
    o = Orchestrator(handle=handle)
    res = o.analyze("Hello there", max_new_tokens=4, run_council=False, run_hallucination=False)
    assert res.answer is not None
    assert "FINAL ANSWER" in res.synthesis
    assert "trace:" in res.decisions[0]


def test_provenance_round_trip(tmp_path):
    import json
    from interpretabile.provenance import TrainingProvenance
    p = tmp_path / "prov.jsonl"
    rec = {
        "step": 0, "gpu_rank": 1, "epoch": 0,
        "batch_indices": [4, 5, 6],
        "batch_hash": "deadbeef",
        "loss": 1.23, "lr": 1e-4,
        "param_grad_norms": {"model.layers.0.mlp.down_proj.weight": 0.4},
        "param_top_changed": {"model.layers.0.mlp.down_proj.weight": [[7, 0.9], [3, 0.7]]},
    }
    p.write_text(json.dumps(rec) + "\n")
    prov = TrainingProvenance.load(str(p))
    assert prov.summary()["n_events"] == 1
    out = prov.explain_neuron("model.layers.0.mlp.down_proj.weight", 7)
    assert out["n_events"] == 1
    assert out["events"][0]["gpu_rank"] == 1
