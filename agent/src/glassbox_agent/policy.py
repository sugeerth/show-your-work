"""Escalation policy — encodes *single strong agent by default*.

Two decisions live here:

* **How many agents?** ``decide_mode`` returns ``"single"`` unless the task is
  both complex *and* decomposable into independent subtasks. The bar for
  ``"multi"`` is deliberately high because coordination is not free.
* **When to involve a human?** ``requires_human`` fires on risky tools or on
  low model confidence, sending the graph through the HITL interrupt.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

_MULTIWORK = re.compile(r"\b(compare|research|evaluate|analyze|survey|contrast|"
                        r"each|both|versus|vs)\b", re.I)
_CONNECTORS = re.compile(r"\band\b|;|\bthen\b|,", re.I)
_HIGH_RISK = re.compile(r"\b(send|email|delete|drop|pay|transfer|deploy|prod|"
                        r"production|wire|purchase|refund)\b", re.I)


@dataclass
class Policy:
    multi_threshold: int = 3
    min_confidence: float = 0.55

    # --- how many agents ---------------------------------------------------
    def assess_complexity(self, task: str) -> dict[str, Any]:
        reasons: list[str] = []
        score = 0

        questions = task.count("?")
        if questions >= 2:
            score += questions
            reasons.append(f"{questions} distinct questions")

        connectors = len(_CONNECTORS.findall(task))
        if connectors:
            score += min(connectors, 3)
            reasons.append(f"{connectors} clause connectors")

        multiwork = bool(_MULTIWORK.search(task))
        if multiwork:
            score += 2
            reasons.append("comparative / research verbs present")

        if len(task) > 160:
            score += 1
            reasons.append("long request")

        high_risk = bool(_HIGH_RISK.search(task))
        if high_risk:
            reasons.append("high-impact keywords present")

        independent = multiwork and connectors >= 1
        return {
            "score": score,
            "reasons": reasons,
            "independent_subtasks": independent,
            "high_risk": high_risk,
        }

    def decide_mode(self, complexity: dict[str, Any]) -> str:
        if (complexity["score"] >= self.multi_threshold
                and complexity["independent_subtasks"]):
            return "multi"
        return "single"          # default

    # --- when to ask a human ----------------------------------------------
    def requires_human(self, *, risky_tool: bool = False,
                       confidence: float | None = None) -> bool:
        if risky_tool:
            return True
        if confidence is not None and confidence < self.min_confidence:
            return True
        return False
