from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    prompt: str = Field(..., description="User prompt to analyze.")
    max_new_tokens: Optional[int] = None
    run_hallucination: Optional[bool] = Field(
        None,
        description="If None, the agent decides based on confidence and lens crystallization.",
    )
    run_council: bool = True
    semantic_n_samples: int = Field(4, ge=2, le=16)


class AnalyzeResponse(BaseModel):
    prompt: str
    answer: str
    trace: dict[str, Any]
    attribution: dict[str, Any]
    hallucination: Optional[dict[str, Any]]
    council: Optional[dict[str, Any]]
    provenance: Optional[dict[str, Any]]
    synthesis: str
    agent_decisions: list[str]


class TraceRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 32


class JudgeRequest(BaseModel):
    prompt: str
    answer: str
    trace_summary: dict[str, Any] = Field(default_factory=dict)
    attribution_summary: Optional[dict[str, Any]] = None
    hallucination_summary: Optional[dict[str, Any]] = None


class HallucinationRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 32
    semantic_n_samples: int = 4


class ProvenanceRequest(BaseModel):
    param: str
    row: int
