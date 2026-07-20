import pytest
from pydantic import ValidationError

from glassbox_agent import default_registry
from glassbox_agent.tools import safe_arithmetic


def test_calculator_runs():
    reg = default_registry()
    out = reg.get("calculator").run({"expression": "128 * 47"})
    assert out["result"] == 128 * 47


def test_calculator_rejects_unsafe_expression():
    with pytest.raises(Exception):
        safe_arithmetic("__import__('os').system('echo hi')")


def test_send_email_is_risky_and_typed():
    reg = default_registry()
    assert reg.risk_map()["send_email"] is True
    # missing required field -> constrained decoding rejects it
    with pytest.raises(ValidationError):
        reg.get("send_email").run({"subject": "hi"})


def test_specs_expose_json_schema():
    reg = default_registry()
    specs = {s["name"]: s for s in reg.specs()}
    assert "input_schema" in specs["calculator"]
    assert "expression" in specs["calculator"]["input_schema"]["properties"]
