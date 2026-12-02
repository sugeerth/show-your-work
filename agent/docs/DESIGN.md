# Design: single strong agent by default

This document explains the architectural stance the code takes and the
trade-offs behind it.

## 1. Thesis

**Default to one strong agent. Escalate to multiple agents only when subtasks are
genuinely independent and parallelizable.**

Multi-agent systems are attractive on a whiteboard — clean separation of
concerns, specialists per task — but each additional agent adds a *coordination
tax*: extra tokens to pass context back and forth, extra latency from serialized
hand-offs, and a larger surface for failures and disagreements. For most tasks a
single capable agent with good tools and retrieval beats a committee.

So the policy layer (`policy.py`) sets a **high bar** for going multi-agent:

```
multi  ⟺  complexity_score ≥ threshold  AND  subtasks are independent
single ⟺  otherwise   (the default)
```

"Independent" is detected from comparative/research verbs (`compare`, `research`,
`evaluate`, `versus`) combined with clause connectors — signals that the task is
actually several tasks wearing a trenchcoat.

## 2. Making the tax visible

The multi-agent path (`graph.py: supervisor`) is intentionally implemented so it
**records what it spent**. Each specialist retrieves independently, and the node
emits a `coordination_tax` block:

```python
{"specialists": 3, "extra_retrievals": 2,
 "note": "single-agent baseline would use 1 retrieval; measure before scaling"}
```

This keeps the default honest: you can *see* the overhead a multi-agent design
incurs on a given task, rather than assuming "more agents = better".

## 3. The single-agent loop

The single path is a ReAct controller (`graph.py: agent`) that alternates between:

1. **retrieve** — two-stage retrieve-then-rerank RAG (`rag.py`), and
2. **tools** — schema-constrained structured calls (`tools.py`),

until it has enough grounded evidence to answer. A step budget bounds the loop.

### Retrieve-then-rerank

- **Stage 1 (recall):** cheap term-frequency scoring over the whole corpus, keep
  top-N.
- **Stage 2 (precision):** rerank the candidates with query-term *coverage* plus a
  *proximity* bonus, keep top-k.

Both scores are returned on every evidence item, so a reviewer can see exactly how
reranking changed the ordering — the retrieval half of the "glass box".

### Constrained decoding for tools

Every tool declares its arguments as a pydantic model. The model *must* emit
arguments that validate against the JSON schema; malformed calls raise before any
side effect. This turns free-form text into typed, checkable actions.

## 4. Human-in-the-loop as a first-class edge

High-impact tools (e.g. `send_email`) are marked `risky`. The agent may *choose*
one, but it is never executed inline — routing goes to the `hitl` node, which
calls LangGraph's `interrupt()`. The graph pauses (state is checkpointed), the
caller is handed the pending action plus its supporting evidence, and execution
resumes only after an explicit `approve` / `deny`. Denials are recorded as tool
results so the agent can adapt.

This is the same escalation principle as low-confidence answers: when the model
isn't sure, or the action is consequential, a human decides.

## 5. Glass-box evaluation

Observability is not an afterthought bolted on with a tracing vendor — it is the
state. Every node appends a structured `trace` event, and `finalize` computes a
per-response **scorecard**:

- **grounded** — fraction of answer terms supported by retrieved evidence,
- **helpful** — non-empty, cited, and moved the plan forward,
- **accurate** — model confidence combined with tool success.

The scorecard is deterministic and computed from the run itself, so it can gate a
response (or a deploy) without a second model in the loop.

## 6. What is deliberately *not* here

- No vector database or embedding service — the RAG stage is a transparent,
  swappable interface; production would drop in a real retriever/reranker behind
  the same two-stage contract.
- No agent framework lock-in beyond LangGraph's `StateGraph` primitives.
- No fabricated benchmarks — the coordination tax is *measured on the run*, not
  quoted from a slide.
