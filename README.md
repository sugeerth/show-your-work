# glassbox-agent

A production-grade **LangGraph** agent that puts a defensible architecture behind
the buzzwords: **one strong agent by default**, with retrieve-then-rerank RAG,
schema-constrained tool calls, a **glass-box** trace + scorecard on every
response, human-in-the-loop escalation for risky actions, and a policy-gated
multi-agent path that **measures its own coordination tax** so it never gets used
reflexively.

Runs fully **offline and deterministically** (no API key, no network) via a
built-in fake model, so the whole system is unit-tested. Swap in Claude
(`claude-opus-4-8`) with one flag for the production path.

```bash
python -m glassbox_agent --demo          # offline, no key needed
```

---

## Why this exists

Most "agent" demos reach for a swarm of agents on the first prompt. In practice a
single strong agent is cheaper, more reliable, and easier to reason about — and
multi-agent systems only pay off when subtasks are genuinely independent. This
project encodes that thesis as executable policy and makes the trade-off
**visible**: when the graph does escalate to multiple agents, it logs the extra
retrievals/latency it just spent (the *coordination tax*), so the default stays
honest. See [`docs/DESIGN.md`](docs/DESIGN.md).

## Capabilities (and where they live)

| Capability | Module | What it does |
|---|---|---|
| Reasoning + planning | `graph.py: triage/planner` | Scores task complexity, drafts a plan |
| Multi-step tool use (ReAct) | `graph.py: agent` | Loops through retrieve/tools until it can answer |
| Retrieve-then-rerank RAG | `rag.py` | Cheap high-recall retrieve → precise rerank, both scores exposed |
| Structured / constrained tool calls | `tools.py` | pydantic-schema args; invalid calls rejected before side effects |
| HITL escalation | `graph.py: hitl` | Risky tools pause the graph at a LangGraph `interrupt()` for approve/deny |
| Single-strong-agent policy | `policy.py` | Default single; escalate to multi only when decomposable |
| Multi-agent coordination + tax | `graph.py: supervisor` | Fans out to specialists and records the overhead |
| Glass-box tracing + scorecard | `trace.py` | Per-node audit trail + grounded/helpful/accurate scorecard |
| Provider-agnostic model | `llm.py` | `FakeLLM` (offline) or `AnthropicLLM` (Claude) behind one protocol |

## Architecture

```mermaid
graph TD
  start([start]) --> triage
  triage -- single --> planner
  triage -- multi --> supervisor
  planner --> agent
  agent -- retrieve --> retrieve
  agent -- tool --> tools
  agent -- final --> reflect
  retrieve --> agent
  tools -- safe --> agent
  tools -- risky --> hitl
  hitl --> agent
  supervisor --> reflect
  reflect --> finalize --> done([end])
```

Regenerate the live diagram any time with `python -m glassbox_agent --mermaid`.

## Quickstart

```bash
git clone <this repo>
cd langgraph-glassbox-agent
pip install -e .

# offline demo — four scenarios (single RAG, tool use, HITL, multi-agent)
python -m glassbox_agent --demo

# one task
python -m glassbox_agent "What is 128 * 47, and how does the coordination tax scale?"

# production backend (Claude)
export ANTHROPIC_API_KEY=...
python -m glassbox_agent --backend anthropic "Explain the single-strong-agent thesis."
```

### As a library

```python
from glassbox_agent import App

app = App(backend="fake")                    # or backend="anthropic"
result = app.run("Explain the single-strong-agent-by-default thesis.")
print(result["answer"])
print(result["scorecard"])                   # {'grounded': .., 'helpful': .., 'accurate': ..}
for step in result["trace"]:                 # full glass-box audit trail
    print(step["node"], step["action"], step["detail"])
```

### Real human-in-the-loop

If you don't pass an `on_human` callback, the graph pauses and hands control back
so a UI can collect the decision, then you resume by `thread_id`:

```python
result = app.run("Send an email to the team.")     # no callback
assert result["status"] == "awaiting_human"
print(result["interrupt"])                          # {tool, args, evidence, ...}
final = app.resume(result["thread_id"], {"approve": True})
```

## Sample output (offline)

```
TASK: What is 128 * 47, and how does the coordination tax scale?
MODE: single   confidence=0.73
EVIDENCE (retrieve → rerank):
  [S2] rerank=0.3956 retrieve=1.2344  The coordination tax
  [S1] rerank=0.3295 retrieve=0.822   Single strong agent by default
ACTIONS:
  - {'type': 'tool', 'tool': 'calculator', 'args': {'expression': '128 * 47'}, 'result': {'result': 6016}}
SCORECARD: {'grounded': 0.519, 'helpful': 1.0, 'accurate': 0.864, ...}
GLASS-BOX TRACE:
  1. [triage  ] assess   — mode=single score=2
  3. [agent   ] decide   — retrieve :: gather grounding evidence first
  4. [retrieve] rag      — 3 reranked hits (top=0.3956)
  5. [agent   ] decide   — tool :: the task calls for the calculator tool
  6. [tools   ] call     — calculator({'expression': '128 * 47'}) → {'result': 6016}
  8. [reflect ] draft    — answer drafted (confidence=0.728)
  9. [finalize] score    — scorecard=...
```

## Testing

```bash
pytest -q          # 17 tests, fully offline
```

Covered: rerank ordering, policy single-vs-multi decisions, schema validation of
tool args, end-to-end single-agent runs, the HITL approve / deny / awaiting-human
paths, and multi-agent coordination-tax accounting.

## Design notes

- **Deterministic core.** The graph depends only on an `LLM` protocol; the
  offline `FakeLLM` makes every branch reproducible and CI-friendly.
- **Checkpointed.** Compiled with a `MemorySaver` so `interrupt()`-based HITL can
  pause and resume across turns.
- **Provider correctness.** The Claude backend uses the official `anthropic` SDK
  with `claude-opus-4-8` and adaptive thinking.

## Roadmap

- Persistent checkpointer (SQLite/Postgres) for durable HITL across restarts
- Real reranker (cross-encoder) behind the same two-stage interface
- Streaming trace to a live glass-box UI

## License

MIT © Sugeerth Murugesan
