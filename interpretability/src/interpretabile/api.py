"""FastAPI surface.

Run:
    uvicorn interpretabile.api:app --reload --port 8000

Endpoints:
    GET  /                — service info
    GET  /models          — registered open-weight models
    GET  /health
    POST /analyze         — full agentic pipeline
    POST /trace           — raw inference trace
    POST /hallucinate     — hallucination probe only
    POST /judge           — council deliberation only
    POST /provenance      — training-event lookup for one (param, row) pair
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .agent import Orchestrator
from .attribution import attribution_summary
from .config import get_settings
from .hallucination import score_hallucination
from .judges import JudgeCouncil
from .models import REGISTRY, load_model
from .provenance import maybe_load
from .schemas import (
    AnalyzeRequest, AnalyzeResponse,
    HallucinationRequest, JudgeRequest, ProvenanceRequest, TraceRequest,
)
from .trace import Tracer, summarize_trace


app = FastAPI(
    title="interpretabile",
    description="Universal interpretability + evaluator-council layer on top of any open-weight LLM.",
    version="0.1.0",
)

# Open CORS so the page works whether served by the API or opened as a file.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_STATIC_DIR = Path(__file__).resolve().parent / "static"
if _STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")


@lru_cache(maxsize=1)
def _orch() -> Orchestrator:
    return Orchestrator()


@app.get("/", include_in_schema=False)
def index():
    """Serve the Chrome UI."""
    idx = _STATIC_DIR / "index.html"
    if idx.exists():
        return FileResponse(idx)
    return _info()


@app.get("/info")
def _info() -> dict[str, Any]:
    s = get_settings()
    return {
        "service": "interpretabile",
        "model": s.model,
        "device": s.device,
        "judges_configured": {
            "openrouter": bool(s.openrouter_api_key) and len(s.openrouter_judges),
            "together":   bool(s.together_api_key) and len(s.together_judges),
            "hf":         bool(s.hf_api_token) and len(s.hf_judges),
            "local":      len(s.local_judges),
        },
        "provenance_loaded": _orch().provenance is not None,
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/models")
def models() -> dict[str, Any]:
    return {
        hf_id: {"family": m.family, "tier": m.tier, "notes": m.notes}
        for hf_id, m in REGISTRY.items()
    }


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest) -> AnalyzeResponse:
    res = _orch().analyze(
        req.prompt,
        max_new_tokens=req.max_new_tokens,
        run_hallucination=req.run_hallucination,
        run_council=req.run_council,
        semantic_n_samples=req.semantic_n_samples,
    )
    return AnalyzeResponse(**res.as_dict())


@app.post("/trace")
def trace_endpoint(req: TraceRequest) -> dict[str, Any]:
    o = _orch()
    t = o.tracer.run(req.prompt, max_new_tokens=req.max_new_tokens)
    return {
        "answer": t.completion,
        "trace": summarize_trace(t),
        "attribution_last_token": attribution_summary(o.handle, t, step_idx=-1, k=8),
    }


@app.post("/hallucinate")
def hallucinate_endpoint(req: HallucinationRequest) -> dict[str, Any]:
    o = _orch()
    t = o.tracer.run(req.prompt, max_new_tokens=req.max_new_tokens)
    rep = score_hallucination(o.handle, t, semantic_n_samples=req.semantic_n_samples)
    return {"answer": t.completion, "report": rep.as_dict()}


@app.post("/judge")
def judge_endpoint(req: JudgeRequest) -> dict[str, Any]:
    council = JudgeCouncil()
    v = council.deliberate(
        req.prompt, req.answer, req.trace_summary,
        req.attribution_summary, req.hallucination_summary,
    )
    return v.as_dict()


@app.post("/provenance")
def provenance_endpoint(req: ProvenanceRequest) -> dict[str, Any]:
    o = _orch()
    if o.provenance is None:
        raise HTTPException(
            status_code=400,
            detail="No provenance loaded.  Set INTERPRETABILE_PROVENANCE_PATH to a JSONL "
                   "produced by the Kaggle training notebook.",
        )
    return o.provenance.explain_neuron(req.param, req.row)
