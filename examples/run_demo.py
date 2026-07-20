"""Library-level walkthrough of glassbox_agent.

Run:  python examples/run_demo.py
(uses the offline deterministic backend — no API key required)
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from glassbox_agent import App                      # noqa: E402
from glassbox_agent.trace import render_report      # noqa: E402


def main() -> None:
    app = App(backend="fake")

    print("### 1) single strong agent + retrieve-then-rerank + tool ###")
    r1 = app.run("What is 128 * 47, and how does the coordination tax scale?")
    print(render_report(r1))

    print("\n### 2) real HITL — pause, inspect, resume ###")
    r2 = app.run("Send an email to the team summarizing the thesis.")  # no callback
    print("status:", r2["status"])
    print("pending approval:", r2["interrupt"])
    r2 = app.resume(r2["thread_id"], {"approve": True, "note": "looks good"})
    print("resumed status:", r2["status"])
    print("final action:", r2["actions"][-1])

    print("\n### 3) multi-agent path measures its coordination tax ###")
    r3 = app.run("Research multi-agent vs single-agent tradeoffs, compare "
                 "coordination cost, and evaluate when to escalate.")
    print("mode:", r3["mode"], "| coordination_tax:", r3["coordination_tax"])


if __name__ == "__main__":
    main()
