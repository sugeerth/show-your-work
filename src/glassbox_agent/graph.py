"""The LangGraph orchestration graph.

Topology::

    START ─▶ triage ─┬─(single)─▶ plan ─▶ agent ⇄ retrieve
                     │                      │  ⇅ tools ─(risky)─▶ hitl ─▶ agent
                     │                      └─(final)─▶ reflect ─▶ finalize ─▶ END
                     └─(multi)──▶ supervisor ─────────▶ reflect ─▶ finalize ─▶ END

* ``triage`` scores complexity and picks single- vs multi-agent (default single).
* ``agent`` is a ReAct controller; it loops through ``retrieve`` (RAG) and
  ``tools`` (structured calls) until it decides to answer.
* Risky tools are *not* executed inline — they route to ``hitl`` which pauses
  the graph via ``interrupt()`` and resumes on a human approve/deny.
* ``supervisor`` is the deliberately-more-expensive multi-agent path; it records
  the coordination tax so the single-agent default stays honest.
* ``reflect`` drafts the grounded answer + confidence; ``finalize`` scores it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .llm import LLM, get_llm
from .policy import Policy
from .rag import RagIndex, default_index
from .state import AgentState
from .tools import ToolRegistry, default_registry
from .trace import event, scorecard


@dataclass
class Deps:
    llm: LLM
    tools: ToolRegistry
    rag: RagIndex
    policy: Policy
    max_steps: int = 6


def _confidence(state: AgentState) -> float:
    ev = state.get("evidence", [])
    top = max((e["rerank_score"] for e in ev), default=0.0)
    tool_ok = all(not a.get("is_error") for a in state.get("actions", [])
                  if a.get("type") == "tool")
    return round(min(1.0, 0.45 + 0.45 * top + (0.1 if tool_ok else 0.0)), 3)


def build_graph(deps: Deps):
    llm, tools, rag, policy = deps.llm, deps.tools, deps.rag, deps.policy

    # ---- nodes -----------------------------------------------------------

    def triage(state: AgentState) -> dict[str, Any]:
        cx = policy.assess_complexity(state["task"])
        mode = policy.decide_mode(cx)
        return {
            "complexity": cx, "mode": mode, "steps": 0,
            "trace": [event("triage", "assess",
                            f"mode={mode} score={cx['score']}", **cx)],
        }

    def plan(state: AgentState) -> dict[str, Any]:
        steps = llm.plan(state["task"])
        return {"plan": steps,
                "trace": [event("planner", "plan", f"{len(steps)} steps", steps=steps)]}

    def agent(state: AgentState) -> dict[str, Any]:
        ctx = {
            "task": state["task"],
            "evidence": state.get("evidence", []),
            "actions": state.get("actions", []),
            "steps": state.get("steps", 0),
            "max_steps": deps.max_steps,
            "tools": tools.risk_map(),
        }
        decision = llm.decide(ctx)
        return {
            "decision": decision,
            "steps": state.get("steps", 0) + 1,
            "trace": [event("agent", "decide",
                            f"{decision.get('action')} :: {decision.get('rationale','')}")],
        }

    def retrieve(state: AgentState) -> dict[str, Any]:
        query = state.get("decision", {}).get("query") or state["task"]
        hits = rag.search(query)
        top = hits[0]["rerank_score"] if hits else 0.0
        return {
            "evidence": hits,
            "actions": [{"type": "retrieve", "query": query, "hits": len(hits)}],
            "trace": [event("retrieve", "rag",
                            f"{len(hits)} reranked hits (top={top})",
                            sources=[h["source"] for h in hits])],
        }

    def run_tool(state: AgentState) -> dict[str, Any]:
        d = state.get("decision", {})
        name, args = d.get("tool"), d.get("args", {})
        risky = tools.risk_map().get(name, False)
        if policy.requires_human(risky_tool=risky):
            return {
                "needs_human": True,
                "pending": {"tool": name, "args": args, "why": "high-impact tool"},
                "trace": [event("tools", "gate",
                                f"'{name}' is risky → escalate to human")],
            }
        # safe tool: validate + execute inline
        try:
            result = tools.get(name).run(args)
            act = {"type": "tool", "tool": name, "args": args, "result": result}
            detail = f"{name}({args}) → {result}"
        except Exception as exc:  # noqa: BLE001 - surfaced to model
            act = {"type": "tool", "tool": name, "args": args,
                   "is_error": True, "error": str(exc)}
            detail = f"{name} failed: {exc}"
        return {"actions": [act],
                "trace": [event("tools", "call", detail)]}

    def hitl(state: AgentState) -> dict[str, Any]:
        pending = state["pending"]
        # ---- graph pauses here until Command(resume=<decision>) ----
        decision = interrupt({
            "type": "approval_request",
            "tool": pending["tool"],
            "args": pending["args"],
            "why": pending.get("why"),
            "evidence": [e["source"] for e in state.get("evidence", [])],
        })
        approved = decision.get("approve", False) if isinstance(decision, dict) \
            else bool(decision)
        if approved:
            try:
                result = tools.get(pending["tool"]).run(pending["args"])
                act = {"type": "tool", "tool": pending["tool"],
                       "args": pending["args"], "result": result, "approved": True}
                detail = f"human approved → executed {pending['tool']}"
            except Exception as exc:  # noqa: BLE001
                act = {"type": "tool", "tool": pending["tool"], "is_error": True,
                       "error": str(exc)}
                detail = f"approved but failed: {exc}"
        else:
            act = {"type": "tool", "tool": pending["tool"],
                   "approved": False, "result": {"status": "denied_by_human"}}
            detail = f"human denied {pending['tool']}"
        return {
            "needs_human": False, "pending": {}, "human_decision": decision if isinstance(decision, dict) else {"approve": approved},
            "actions": [act],
            "trace": [event("hitl", "resume", detail)],
        }

    def supervisor(state: AgentState) -> dict[str, Any]:
        """Deliberately-costlier multi-agent path; records the coordination tax."""
        subtasks = llm.decompose(state["task"])
        best: dict[str, dict[str, Any]] = {}
        specialist_calls = 0
        for st in subtasks:
            hits = rag.search(st)          # each specialist retrieves independently
            specialist_calls += 1          # + would be a full LLM call in prod
            for h in hits[:1]:
                # specialists retrieve independently, so the same doc can come
                # back more than once — keep its best-scoring copy
                prev = best.get(h["source"])
                if prev is None or h["rerank_score"] > prev["rerank_score"]:
                    best[h["source"]] = h
        # merged evidence is presented in rerank order, like the single-agent path
        all_ev = sorted(best.values(), key=lambda e: e["rerank_score"], reverse=True)
        # single-agent baseline is 1 retrieval + 1 answer; multi is N + synth
        tax = {
            "specialists": len(subtasks),
            "extra_retrievals": max(0, specialist_calls - 1),
            "note": "single-agent baseline would use 1 retrieval; measure before scaling",
        }
        return {
            "evidence": all_ev,
            "actions": [{"type": "multiagent", "subtasks": subtasks}],
            "coordination_tax": tax,
            "trace": [event("supervisor", "dispatch",
                            f"{len(subtasks)} specialists; tax={tax['extra_retrievals']} extra retrievals",
                            subtasks=subtasks)],
        }

    def reflect(state: AgentState) -> dict[str, Any]:
        answer = llm.answer(state["task"], state.get("evidence", []))
        conf = _confidence(state)
        return {
            "answer": answer, "confidence": conf,
            "trace": [event("reflect", "draft",
                            f"answer drafted (confidence={conf})")],
        }

    def finalize(state: AgentState) -> dict[str, Any]:
        card = scorecard(state)
        return {"scorecard": card,
                "trace": [event("finalize", "score", f"scorecard={card}")]}

    # ---- routers ---------------------------------------------------------

    def route_mode(state: AgentState) -> str:
        return state["mode"]

    def route_agent(state: AgentState) -> str:
        if state.get("steps", 0) > deps.max_steps:
            return "reflect"
        action = state.get("decision", {}).get("action", "final")
        if action == "retrieve":
            return "retrieve"
        if action == "tool":
            return "tools"
        return "reflect"

    def route_after_tools(state: AgentState) -> str:
        return "hitl" if state.get("needs_human") else "agent"

    # ---- assembly --------------------------------------------------------

    b = StateGraph(AgentState)
    for name, fn in [("triage", triage), ("planner", plan), ("agent", agent),
                     ("retrieve", retrieve), ("tools", run_tool), ("hitl", hitl),
                     ("supervisor", supervisor), ("reflect", reflect),
                     ("finalize", finalize)]:
        b.add_node(name, fn)

    b.add_edge(START, "triage")
    b.add_conditional_edges("triage", route_mode,
                            {"single": "planner", "multi": "supervisor"})
    b.add_edge("planner", "agent")
    b.add_conditional_edges("agent", route_agent,
                            {"retrieve": "retrieve", "tools": "tools",
                             "reflect": "reflect"})
    b.add_edge("retrieve", "agent")
    b.add_conditional_edges("tools", route_after_tools,
                            {"hitl": "hitl", "agent": "agent"})
    b.add_edge("hitl", "agent")
    b.add_edge("supervisor", "reflect")
    b.add_edge("reflect", "finalize")
    b.add_edge("finalize", END)

    return b.compile(checkpointer=MemorySaver())


def default_deps(backend: str = "fake", max_steps: int = 6) -> Deps:
    return Deps(llm=get_llm(backend), tools=default_registry(),
                rag=default_index(), policy=Policy(), max_steps=max_steps)
