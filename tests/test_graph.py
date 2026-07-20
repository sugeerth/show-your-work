"""End-to-end graph behaviour with the deterministic offline backend."""

from glassbox_agent import App


def _nodes(result):
    return [e["node"] for e in result["trace"]]


def test_single_agent_grounded_answer():
    app = App(backend="fake")
    result = app.run("Explain the single-strong-agent-by-default thesis.")
    assert result["status"] == "done"
    assert result["mode"] == "single"
    # planned, retrieved, reflected, finalized
    assert {"triage", "planner", "retrieve", "reflect", "finalize"} <= set(_nodes(result))
    assert result["answer"]
    assert result["evidence"], "should have retrieved evidence"
    sc = result["scorecard"]
    assert set(sc) >= {"grounded", "helpful", "accurate"}
    assert sc["grounded"] > 0.0


def test_calculator_tool_is_used():
    app = App(backend="fake")
    result = app.run("What is 128 * 47 given the coordination tax discussion?")
    tool_actions = [a for a in result["actions"] if a.get("type") == "tool"]
    assert tool_actions and tool_actions[0]["tool"] == "calculator"
    assert tool_actions[0]["result"]["result"] == 128 * 47


def test_hitl_approve_executes_risky_tool():
    app = App(backend="fake")
    approvals = []

    def approve(payload):
        approvals.append(payload)
        return {"approve": True}

    result = app.run("Send an email to the team summarizing the tax.",
                     on_human=approve)
    assert approvals and approvals[0]["tool"] == "send_email"
    assert "hitl" in _nodes(result)
    tool_actions = [a for a in result["actions"] if a.get("type") == "tool"]
    assert tool_actions[-1].get("approved") is True
    assert tool_actions[-1]["result"]["status"] == "sent"


def test_hitl_deny_records_denial():
    app = App(backend="fake")
    result = app.run("Send an email to the team.",
                     on_human=lambda p: {"approve": False})
    tool_actions = [a for a in result["actions"] if a.get("type") == "tool"]
    assert tool_actions[-1].get("approved") is False
    assert tool_actions[-1]["result"]["status"] == "denied_by_human"


def test_hitl_awaiting_human_when_no_callback():
    app = App(backend="fake")
    result = app.run("Send an email to the team.")  # no on_human
    assert result["status"] == "awaiting_human"
    assert result["interrupt"]["tool"] == "send_email"
    # a real UI can resume with the returned thread_id
    resumed = app.resume(result["thread_id"], {"approve": True})
    assert resumed["status"] == "done"


def test_multi_agent_path_records_coordination_tax():
    app = App(backend="fake")
    task = ("Research multi-agent vs single-agent tradeoffs, compare coordination "
            "cost, and evaluate when to escalate.")
    result = app.run(task)
    assert result["mode"] == "multi"
    assert "supervisor" in _nodes(result)
    assert result["coordination_tax"]["specialists"] >= 2
    assert "extra_retrievals" in result["coordination_tax"]
