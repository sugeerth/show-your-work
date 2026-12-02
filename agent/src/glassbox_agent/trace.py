"""Glass-box tracing and the per-response scorecard.

``event`` produces a structured trace record for a node; the graph accumulates
these so every run can be replayed and audited. ``scorecard`` distils the final
state into grounded / helpful / accurate metrics — the same shape as the
Glass-Box RAG demo — computed deterministically from the evidence and answer.
"""

from __future__ import annotations

import re
from typing import Any

_WORD = re.compile(r"[a-z0-9]+")


def event(node: str, action: str, detail: str, **extra: Any) -> dict[str, Any]:
    ev = {"node": node, "action": action, "detail": detail}
    ev.update(extra)
    return ev


def _terms(text: str) -> set[str]:
    stop = {"the", "a", "an", "is", "of", "to", "and", "in", "on", "for",
            "this", "that", "with", "it", "as", "by", "be", "are"}
    return {t for t in _WORD.findall((text or "").lower()) if t not in stop}


def scorecard(state: dict[str, Any]) -> dict[str, Any]:
    answer = state.get("answer", "") or ""
    evidence = state.get("evidence", []) or []
    plan = state.get("plan", []) or []
    actions = state.get("actions", []) or []
    confidence = float(state.get("confidence", 0.0))

    # grounded: fraction of answer terms supported by retrieved evidence
    ev_terms: set[str] = set()
    for e in evidence:
        ev_terms |= _terms(e.get("text", ""))
    ans_terms = _terms(answer)
    grounded = (len(ans_terms & ev_terms) / len(ans_terms)) if ans_terms else 0.0

    # helpful: non-empty answer that cites sources and moved the plan forward
    cites = bool(re.search(r"\[S\d+\]", answer))
    helpful = 0.0
    if answer:
        helpful = 0.5 + 0.3 * cites + 0.2 * (1 if actions else 0)
    tool_ok = all(not a.get("is_error") for a in actions if a.get("type") == "tool")
    accurate = round(min(1.0, 0.5 * confidence + 0.5 * (1.0 if tool_ok else 0.0)), 3)

    return {
        "grounded": round(min(1.0, grounded), 3),
        "helpful": round(min(1.0, helpful), 3),
        "accurate": accurate,
        "plan_steps": len(plan),
        "actions": len(actions),
    }


def render_trace(trace: list[dict[str, Any]]) -> str:
    lines = []
    for i, e in enumerate(trace, 1):
        extra = {k: v for k, v in e.items()
                 if k not in ("node", "action", "detail")}
        suffix = f"  {extra}" if extra else ""
        lines.append(f"{i:2d}. [{e['node']:<11}] {e['action']:<10} — {e['detail']}{suffix}")
    return "\n".join(lines)


def render_report(state: dict[str, Any]) -> str:
    out = []
    out.append(f"TASK: {state.get('task','')}")
    out.append(f"MODE: {state.get('mode','?')}   "
               f"confidence={state.get('confidence', 0):.2f}")
    cx = state.get("complexity", {})
    if cx:
        out.append(f"COMPLEXITY: score={cx.get('score')} "
                   f"reasons={cx.get('reasons')}")
    if state.get("plan"):
        out.append("PLAN:")
        for s in state["plan"]:
            out.append(f"  - {s}")
    if state.get("evidence"):
        out.append("EVIDENCE (retrieve → rerank):")
        for e in state["evidence"]:
            out.append(f"  [{e['source']}] rerank={e['rerank_score']} "
                       f"retrieve={e['retrieve_score']}  {e['title']}")
    if state.get("actions"):
        out.append("ACTIONS:")
        for a in state["actions"]:
            out.append(f"  - {a}")
    if state.get("coordination_tax"):
        out.append(f"COORDINATION TAX: {state['coordination_tax']}")
    out.append("")
    out.append(f"ANSWER:\n  {state.get('answer','')}")
    out.append("")
    out.append(f"SCORECARD: {state.get('scorecard', {})}")
    out.append("")
    out.append("GLASS-BOX TRACE:")
    out.append(render_trace(state.get("trace", [])))
    return "\n".join(out)
