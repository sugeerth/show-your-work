"""Structured tools with constrained (schema-validated) arguments.

Every tool declares its argument shape as a pydantic v2 model. The model is the
"constrained decoding" contract: the agent must emit arguments that validate
against the JSON schema, and invalid calls are rejected before any side effect.
Tools also carry a ``risky`` flag that the policy layer uses to gate execution
behind human approval.
"""

from __future__ import annotations

import ast
import operator as _op
from dataclasses import dataclass
from typing import Any, Callable

from pydantic import BaseModel, Field

# --- a tiny safe arithmetic evaluator (no eval / no builtins) ---------------

_BINOPS = {ast.Add: _op.add, ast.Sub: _op.sub, ast.Mult: _op.mul,
           ast.Div: _op.truediv, ast.Pow: _op.pow, ast.Mod: _op.mod}
_UNOPS = {ast.USub: _op.neg, ast.UAdd: _op.pos}


def safe_arithmetic(expr: str) -> float:
    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            return _BINOPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNOPS:
            return _UNOPS[type(node.op)](_eval(node.operand))
        raise ValueError("unsupported expression")
    return _eval(ast.parse(expr, mode="eval").body)


# --- argument schemas -------------------------------------------------------


class CalculatorArgs(BaseModel):
    expression: str = Field(..., description="An arithmetic expression, e.g. '128 * 47'")


class SendEmailArgs(BaseModel):
    to: str = Field(..., description="Recipient address")
    subject: str = Field(..., description="Subject line")
    body: str = Field(..., description="Message body")


# --- tool container & registry ---------------------------------------------


@dataclass
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    func: Callable[..., Any]
    risky: bool = False

    def schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.args_model.model_json_schema(),
        }

    def run(self, args: dict[str, Any]) -> Any:
        validated = self.args_model(**args)          # raises pydantic.ValidationError
        return self.func(**validated.model_dump())


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> Tool:
        self._tools[tool.name] = tool
        return tool

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"unknown tool: {name}")
        return self._tools[name]

    def names(self) -> list[str]:
        return list(self._tools)

    def risk_map(self) -> dict[str, bool]:
        return {n: t.risky for n, t in self._tools.items()}

    def specs(self) -> list[dict[str, Any]]:
        return [t.schema() for t in self._tools.values()]


def default_registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(Tool(
        name="calculator",
        description="Evaluate a basic arithmetic expression.",
        args_model=CalculatorArgs,
        func=lambda expression: {"result": safe_arithmetic(expression)},
    ))
    reg.register(Tool(
        name="send_email",
        description="Send an email. High-impact: requires human approval.",
        args_model=SendEmailArgs,
        func=lambda to, subject, body: {"status": "sent", "to": to, "subject": subject},
        risky=True,
    ))
    return reg
