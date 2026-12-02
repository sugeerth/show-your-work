from glassbox_agent import Policy


def test_simple_task_stays_single():
    p = Policy()
    cx = p.assess_complexity("Explain the coordination tax.")
    assert p.decide_mode(cx) == "single"


def test_decomposable_research_escalates_to_multi():
    p = Policy()
    task = ("Research multi-agent vs single-agent tradeoffs, compare coordination "
            "cost, and evaluate when to escalate.")
    cx = p.assess_complexity(task)
    assert cx["independent_subtasks"] is True
    assert p.decide_mode(cx) == "multi"


def test_high_risk_keyword_flagged():
    p = Policy()
    cx = p.assess_complexity("Send an email to the whole team.")
    assert cx["high_risk"] is True


def test_requires_human_on_risky_tool_or_low_confidence():
    p = Policy(min_confidence=0.6)
    assert p.requires_human(risky_tool=True) is True
    assert p.requires_human(risky_tool=False, confidence=0.3) is True
    assert p.requires_human(risky_tool=False, confidence=0.9) is False
