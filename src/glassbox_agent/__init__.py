"""glassbox_agent — an offline-deterministic LangGraph agent.

Single strong agent by default, with retrieve-then-rerank RAG, schema-constrained
tool calls, a glass-box trace + scorecard, human-in-the-loop escalation, and a
policy-gated multi-agent path that measures its own coordination tax.
"""

from .app import App
from .graph import Deps, build_graph, default_deps
from .llm import AnthropicLLM, FakeLLM, get_llm
from .policy import Policy
from .rag import RagIndex, default_index
from .tools import ToolRegistry, default_registry
from .trace import render_report, scorecard

__version__ = "0.1.0"

__all__ = [
    "App", "Deps", "build_graph", "default_deps",
    "FakeLLM", "AnthropicLLM", "get_llm",
    "Policy", "RagIndex", "default_index",
    "ToolRegistry", "default_registry",
    "scorecard", "render_report", "__version__",
]
