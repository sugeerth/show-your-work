"""End-to-end example.  Run after `pip install -e .`:

    python3 examples/analyze.py "What is the capital of Australia?"

This loads the configured model (default: gpt2), runs the full agentic pipeline,
and prints the synthesis.
"""
from __future__ import annotations

import json
import sys

from interpretabile import Orchestrator


def main() -> int:
    prompt = " ".join(sys.argv[1:]) or "What is the capital of Australia?"
    orch = Orchestrator()
    result = orch.analyze(prompt, max_new_tokens=24, run_council=False)

    print(result.synthesis)
    print()
    print("--- raw analysis (truncated) ---")
    payload = result.as_dict()
    # Trim heavy fields for readability
    payload["trace"] = {**payload["trace"], "steps": payload["trace"]["steps"][:2]}
    print(json.dumps(payload, indent=2, default=str)[:2500])
    return 0


if __name__ == "__main__":
    sys.exit(main())
