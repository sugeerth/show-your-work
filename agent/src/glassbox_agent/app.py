"""High-level runner around the compiled graph, including HITL resume."""

from __future__ import annotations

import uuid
from typing import Any, Callable

from langgraph.types import Command

from .graph import Deps, build_graph, default_deps


class App:
    def __init__(self, deps: Deps | None = None, backend: str = "fake",
                 max_steps: int = 6):
        self.deps = deps or default_deps(backend=backend, max_steps=max_steps)
        self.graph = build_graph(self.deps)

    # -- introspection -----------------------------------------------------
    def mermaid(self) -> str:
        return self.graph.get_graph().draw_mermaid()

    # -- execution ---------------------------------------------------------
    def run(self, task: str,
            on_human: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
            thread_id: str | None = None) -> dict[str, Any]:
        """Run a task to completion.

        If the graph escalates to a human and ``on_human`` is provided, it is
        called with the approval payload and its return value resumes the graph.
        If ``on_human`` is ``None``, control is returned to the caller with
        ``status="awaiting_human"`` so a real UI can collect the decision and
        call :meth:`resume`.
        """
        config = {"configurable": {"thread_id": thread_id or uuid.uuid4().hex}}
        init: dict[str, Any] = {"task": task, "steps": 0,
                                "evidence": [], "actions": [], "trace": []}
        self.graph.invoke(init, config)
        return self._drive(config, on_human)

    def resume(self, thread_id: str, decision: dict[str, Any],
               on_human: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
               ) -> dict[str, Any]:
        config = {"configurable": {"thread_id": thread_id}}
        self.graph.invoke(Command(resume=decision), config)
        return self._drive(config, on_human)

    # -- internals ---------------------------------------------------------
    def _drive(self, config: dict[str, Any], on_human) -> dict[str, Any]:
        while True:
            snap = self.graph.get_state(config)
            if not snap.next:                      # graph finished
                out = dict(snap.values)
                out["status"] = "done"
                out["thread_id"] = config["configurable"]["thread_id"]
                return out
            payload = self._interrupt_payload(snap)
            if payload is None:                    # paused but no interrupt (shouldn't happen)
                out = dict(snap.values)
                out["status"] = "paused"
                out["thread_id"] = config["configurable"]["thread_id"]
                return out
            if on_human is None:                   # hand control back for real HITL
                out = dict(snap.values)
                out["status"] = "awaiting_human"
                out["interrupt"] = payload
                out["thread_id"] = config["configurable"]["thread_id"]
                return out
            decision = on_human(payload)
            self.graph.invoke(Command(resume=decision), config)

    @staticmethod
    def _interrupt_payload(snap) -> dict[str, Any] | None:
        for task in getattr(snap, "tasks", ()) or ():
            for intr in getattr(task, "interrupts", ()) or ():
                return intr.value
        return None
