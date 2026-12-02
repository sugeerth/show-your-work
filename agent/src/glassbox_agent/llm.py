"""Pluggable LLM backends.

The graph never imports a provider directly — it talks to the small ``LLM``
protocol below. That keeps the whole system:

* **offline & deterministic** by default (``FakeLLM``) so tests and demos run
  with no API key and no network, and
* **swappable to a real model** via ``AnthropicLLM`` (Claude ``claude-opus-4-8``) when
  you set ``ANTHROPIC_API_KEY`` and pass ``backend="anthropic"``.

Both backends expose the same four capabilities the graph needs: ``plan``,
``decide`` (the ReAct step), ``answer``, and ``decompose`` (multi-agent).
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Protocol

# ----------------------------------------------------------------------------
# Interface
# ----------------------------------------------------------------------------


class LLM(Protocol):
    def plan(self, task: str) -> list[str]: ...
    def decide(self, ctx: dict[str, Any]) -> dict[str, Any]: ...
    def answer(self, task: str, evidence: list[dict[str, Any]]) -> str: ...
    def decompose(self, task: str) -> list[str]: ...


# ----------------------------------------------------------------------------
# Deterministic offline backend
# ----------------------------------------------------------------------------

_MATH = re.compile(r"(\d[\d\s+\-*/().]*\d)")
_SEND = re.compile(r"\b(send|email|e-mail|notify|message|dm)\b", re.I)


class FakeLLM:
    """A rule-based stand-in that produces *structured* outputs deterministically.

    It is not "smart", but it drives the graph through every branch so the
    architecture — planning, retrieve-then-rerank, structured tool calls, HITL
    escalation, multi-agent hand-off — is fully exercised offline.
    """

    def plan(self, task: str) -> list[str]:
        steps = ["Clarify the request", "Retrieve grounding evidence"]
        if _MATH.search(task):
            steps.append("Run a calculation with the calculator tool")
        if _SEND.search(task):
            steps.append("Prepare an outbound message (requires human approval)")
        steps.append("Compose a grounded, cited answer")
        return steps

    def decide(self, ctx: dict[str, Any]) -> dict[str, Any]:
        task = ctx["task"]
        evidence = ctx.get("evidence", [])
        actions = ctx.get("actions", [])
        steps = ctx.get("steps", 0)
        max_steps = ctx.get("max_steps", 6)
        tools = ctx.get("tools", {})  # name -> risky?

        if steps >= max_steps:
            return {"action": "final", "rationale": "step budget reached"}
        if not evidence:
            return {"action": "retrieve", "query": task,
                    "rationale": "gather grounding evidence before acting"}

        used_tool = any(a.get("type") == "tool" for a in actions)
        if not used_tool:
            picked = self._pick_tool(task, tools)
            if picked:
                name, args = picked
                return {"action": "tool", "tool": name, "args": args,
                        "rationale": f"the task calls for the {name} tool"}
        return {"action": "final", "rationale": "evidence is sufficient to answer"}

    @staticmethod
    def _pick_tool(task: str, tools: dict[str, bool]):
        if "send_email" in tools and _SEND.search(task):
            return "send_email", {
                "to": "team@example.com",
                "subject": "Summary",
                "body": f"Summary for request: {task[:120]}",
            }
        if "calculator" in tools:
            m = _MATH.search(task)
            if m:
                return "calculator", {"expression": m.group(1).strip()}
        return None

    def answer(self, task: str, evidence: list[dict[str, Any]]) -> str:
        if not evidence:
            return f"I could not find supporting evidence for: {task}"
        top = evidence[: min(3, len(evidence))]
        cites = ", ".join(f"[{e['source']}]" for e in top)
        lead = top[0]["text"].split(". ")[0].strip()
        return (f"{lead}. This is grounded in the retrieved sources ({cites}). "
                f"Request addressed: {task}")

    def decompose(self, task: str) -> list[str]:
        parts = re.split(r"\band\b|,|;|\bthen\b", task, flags=re.I)
        subs = [p.strip().rstrip("?.").strip() for p in parts if len(p.strip()) > 8]
        return subs[:3] or [task]


# ----------------------------------------------------------------------------
# Anthropic (Claude) backend — optional, production path
# ----------------------------------------------------------------------------


class AnthropicLLM:
    """Claude backend using the official ``anthropic`` SDK.

    Defaults to ``claude-opus-4-8`` with adaptive thinking. Structured steps
    (``plan``/``decide``/``decompose``) ask Claude for JSON and parse it; the
    call degrades gracefully across SDK versions.
    """

    def __init__(self, model: str = "claude-opus-4-8", max_tokens: int = 2000):
        import anthropic  # imported lazily so the package works without it

        self._client = anthropic.Anthropic()
        self._model = model
        self._max_tokens = max_tokens

    def _call(self, system: str, prompt: str) -> str:
        kwargs: dict[str, Any] = dict(
            model=self._model,
            max_tokens=self._max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        try:  # adaptive thinking on current Claude models
            resp = self._client.messages.create(thinking={"type": "adaptive"}, **kwargs)
        except TypeError:
            resp = self._client.messages.create(**kwargs)
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")

    def _json(self, system: str, prompt: str, default: Any) -> Any:
        raw = self._call(system + " Respond with ONLY valid JSON, no prose.", prompt)
        m = re.search(r"[\[{].*[\]}]", raw, re.S)
        try:
            return json.loads(m.group(0) if m else raw)
        except Exception:
            return default

    def plan(self, task: str) -> list[str]:
        out = self._json("You are a planner. Return a JSON list of 3-5 short steps.",
                         f"Task: {task}", ["Retrieve evidence", "Answer"])
        return [str(s) for s in out][:5]

    def decide(self, ctx: dict[str, Any]) -> dict[str, Any]:
        schema = ('{"action":"retrieve|tool|final","query":"...",'
                  '"tool":"...","args":{...},"rationale":"..."}')
        out = self._json(
            "You are a ReAct controller. Choose the next action. "
            f"Available tools: {list(ctx.get('tools', {}))}. Schema: {schema}",
            json.dumps({k: ctx.get(k) for k in ("task", "evidence", "actions", "steps")},
                       default=str),
            {"action": "final", "rationale": "fallback"},
        )
        return out if isinstance(out, dict) else {"action": "final"}

    def answer(self, task: str, evidence: list[dict[str, Any]]) -> str:
        ev = "\n".join(f"[{e['source']}] {e['text']}" for e in evidence[:5])
        return self._call(
            "Answer the task grounded strictly in the evidence. Cite sources like [S1].",
            f"Task: {task}\n\nEvidence:\n{ev}",
        )

    def decompose(self, task: str) -> list[str]:
        out = self._json("Split the task into 2-3 independent subtasks. JSON list.",
                         f"Task: {task}", [task])
        return [str(s) for s in out][:3]


# ----------------------------------------------------------------------------
# Factory
# ----------------------------------------------------------------------------


def get_llm(backend: str = "fake", **kwargs: Any) -> LLM:
    backend = (backend or "fake").lower()
    if backend in ("fake", "offline", "deterministic"):
        return FakeLLM()
    if backend in ("anthropic", "claude"):
        if not os.getenv("ANTHROPIC_API_KEY"):
            raise RuntimeError(
                "backend='anthropic' needs ANTHROPIC_API_KEY. "
                "Use backend='fake' for the offline demo.")
        return AnthropicLLM(**kwargs)
    raise ValueError(f"unknown backend: {backend!r}")
