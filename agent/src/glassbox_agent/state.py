"""Shared graph state.

The state is intentionally a plain ``TypedDict`` so every field is inspectable
in the glass-box trace. Accumulating fields (``evidence``, ``actions``,
``trace``) use ``operator.add`` reducers so each node returns only the *delta*
it produced and LangGraph concatenates them.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class AgentState(TypedDict, total=False):
    # --- inputs ---
    task: str

    # --- planning / routing ---
    plan: list[str]
    mode: str                    # "single" | "multi"
    complexity: dict[str, Any]
    decision: dict[str, Any]     # latest ReAct action decision
    steps: int

    # --- accumulating evidence & audit (glass box) ---
    evidence: Annotated[list[dict[str, Any]], operator.add]
    actions: Annotated[list[dict[str, Any]], operator.add]
    trace: Annotated[list[dict[str, Any]], operator.add]

    # --- human-in-the-loop ---
    needs_human: bool
    pending: dict[str, Any]      # action awaiting approval
    human_decision: dict[str, Any]

    # --- outputs ---
    confidence: float
    answer: str
    scorecard: dict[str, Any]
    coordination_tax: dict[str, Any]
