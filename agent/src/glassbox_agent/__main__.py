"""CLI:  python -m glassbox_agent "your task"   |   python -m glassbox_agent --demo"""

from __future__ import annotations

import argparse
import sys

from .app import App
from .trace import render_report


def _auto_approve(payload: dict) -> dict:
    print(f"\n  ⏸  HITL: approve {payload['tool']}({payload['args']})? "
          f"[auto-approving in demo]\n")
    return {"approve": True, "note": "approved by demo policy"}


def _demo(backend: str) -> None:
    app = App(backend=backend)
    scenarios = [
        "Explain the single-strong-agent-by-default thesis using the docs.",
        "What is 128 * 47, and how does the coordination tax scale?",
        "Draft and send an email to the team summarizing the coordination tax.",
        "Research multi-agent vs single-agent tradeoffs, compare coordination "
        "cost, and evaluate when to escalate.",
    ]
    for i, task in enumerate(scenarios, 1):
        print("=" * 78)
        print(f"SCENARIO {i}")
        print("=" * 78)
        result = app.run(task, on_human=_auto_approve)
        print(render_report(result))
        print()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="glassbox_agent")
    p.add_argument("task", nargs="?", help="task to run")
    p.add_argument("--demo", action="store_true", help="run the built-in scenarios")
    p.add_argument("--backend", default="fake",
                   help="'fake' (offline, default) or 'anthropic'")
    p.add_argument("--mermaid", action="store_true", help="print the graph diagram")
    args = p.parse_args(argv)

    if args.mermaid:
        print(App(backend=args.backend).mermaid())
        return 0
    if args.demo or not args.task:
        _demo(args.backend)
        return 0

    app = App(backend=args.backend)
    result = app.run(args.task, on_human=_auto_approve)
    print(render_report(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
