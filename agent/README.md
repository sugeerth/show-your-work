# langgraph-glassbox-agent

**An AI agent that shows its work: every answer ships with the evidence it used, the tools it called, and a score for how well it was grounded.**

[![ci](https://github.com/sugeerth/langgraph-glassbox-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/sugeerth/langgraph-glassbox-agent/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![langgraph](https://img.shields.io/badge/LangGraph-0.3.x-orange)
![offline](https://img.shields.io/badge/runs%20offline-no%20API%20key-lightgrey)
![license](https://img.shields.io/badge/license-MIT-black)

> When an agent hands you an answer, you usually cannot tell whether it read a source or invented one, whether the multi-agent fan-out actually bought you anything, or whether it is one prompt away from sending a real email. This project makes all three visible: retrieval returns both its stage-1 and stage-2 scores, the multi-agent path logs the extra work it just spent, and high-impact tools stop the graph dead until a human approves. The whole thing runs offline and deterministically, so the architecture is unit-tested rather than demoed.

---

## Quickstart

Runs fully offline. No API key, no network, no vector database.

```bash
git clone https://github.com/sugeerth/langgraph-glassbox-agent.git
cd langgraph-glassbox-agent
python3 -m pip install -r requirements.txt

# four scenarios: RAG, tool use, human-in-the-loop, multi-agent
PYTHONPATH=src python3 -m glassbox_agent --demo

# or a single task
PYTHONPATH=src python3 -m glassbox_agent "What is 128 * 47, and how does the coordination tax scale?"
```

Output of that second command (real run, lines elided with `…`):

```
MODE: single   confidence=0.73
EVIDENCE (retrieve → rerank):
  [S2] rerank=0.3956 retrieve=1.2344  The coordination tax
  [S1] rerank=0.3295 retrieve=0.822  Single strong agent by default
  [S4] rerank=0.2615 retrieve=0.6963  Glass-box evaluation
ACTIONS:
  - {'type': 'retrieve', 'query': 'What is 128 * 47, …', 'hits': 3}
  - {'type': 'tool', 'tool': 'calculator', 'args': {'expression': '128 * 47'}, 'result': {'result': 6016}}

SCORECARD: {'grounded': 0.519, 'helpful': 1.0, 'accurate': 0.864, 'plan_steps': 4, 'actions': 2}

GLASS-BOX TRACE:
 1. [triage     ] assess     — mode=single score=2  {…}
 …
 3. [agent      ] decide     — retrieve :: gather grounding evidence before acting
 4. [retrieve   ] rag        — 3 reranked hits (top=0.3956)  {'sources': ['S2', 'S1', 'S4']}
 …
 6. [tools      ] call       — calculator({'expression': '128 * 47'}) → {'result': 6016}
 …
 9. [finalize   ] score      — scorecard={'grounded': 0.519, 'helpful': 1.0, 'accurate': 0.864, …}
```

`python3 -m pip install -e .` installs it as a package, which drops the `PYTHONPATH=src`
prefix and adds a `glassbox-agent` console script. The test suite needs the dev extra
(`pip install -e ".[dev]"`); the optional Claude backend needs
`pip install -e ".[anthropic]"` and `ANTHROPIC_API_KEY`.

For the library-level equivalent — including a real pause-and-resume across two `App`
calls — run `python3 examples/run_demo.py`.

---

## How it works

```mermaid
flowchart TD
  START([START]) --> triage
  triage -->|single| planner
  triage -->|multi| supervisor
  planner --> agent
  agent -->|retrieve| retrieve
  agent -->|tool| tools
  agent -->|final| reflect
  retrieve --> agent
  tools -->|safe| agent
  tools -->|risky| hitl
  hitl --> agent
  supervisor --> reflect
  reflect --> finalize --> END([END])
```

Nine nodes, three routers (`route_mode`, `route_agent`, `route_after_tools` in
`graph.py`). The diagram above is hand-drawn to match the edges declared in
`build_graph`; to print the compiled graph's own rendering instead, run
`PYTHONPATH=src python3 -m glassbox_agent --mermaid`.

**`triage` picks one agent, not a swarm.** `policy.py` scores the task and only
returns `"multi"` when it is both complex *and* decomposable into independent
subtasks. Everything else stays single — the cheap, debuggable default.

**`supervisor` prices its own overhead.** When the graph does fan out, it emits a
`coordination_tax` block (`{"specialists": 3, "extra_retrievals": 2, ...}`) so the
cost of the multi-agent path is a number in the trace, not a vibe.

**`retrieve` is two-stage and transparent.** `rag.py` runs cheap high-recall
term-frequency retrieval, then reranks on query coverage plus term proximity. Every
evidence item carries *both* scores, so you can see how reranking changed the order.

**`tools` cannot fire a risky action.** Each tool in `tools.py` declares its arguments
as a pydantic model, so malformed calls raise before any side effect. Tools flagged
`risky=True` are never executed inline — they route to `hitl`, which calls LangGraph's
`interrupt()`. The graph checkpoints and pauses; `App.resume(thread_id, {"approve": ...})`
in `app.py` picks it back up.

**`finalize` scores the run.** `trace.py` computes grounded / helpful / accurate from
the run's own state — deterministically, with no second model in the loop — so the
scorecard can gate a response in CI.

**The model is swappable.** `graph.py` never imports a provider; it depends on the
four-method `LLM` protocol in `llm.py`. `FakeLLM` drives every branch offline;
`AnthropicLLM` is the production path.

---

## Results

Tests need the dev extra first: `python3 -m pip install -e ".[dev]"`.

| What | Number | How to reproduce |
|---|---|---|
| Test suite | 17 passed, 0 skipped | `python3 -m pytest -q` |
| Coverage by area | 6 graph / 4 policy / 4 tools / 3 RAG | `python3 -m pytest --collect-only -q` |
| CI matrix | Python 3.10, 3.11, 3.12 | `.github/workflows/ci.yml` |
| Multi-agent cost, scenario 4 | 3 specialists, 2 extra retrievals vs a 1-retrieval baseline | `--demo`, scenario 4 |
| Scorecard, scenario 2 | grounded 0.519, helpful 1.0, accurate 0.864 | `--demo`, scenario 2 |

Two `--demo` runs are byte-identical — the default backend has no sampling and no
clock or network in the loop:

```bash
diff <(PYTHONPATH=src python3 -m glassbox_agent --demo) \
     <(PYTHONPATH=src python3 -m glassbox_agent --demo) && echo identical
```

The suite makes no network calls: `FakeLLM` is the default backend and `anthropic` is
an optional, lazily-imported dependency that the tests never construct.

The HITL paths are covered in all three states — approve, deny, and
`awaiting_human` (paused, resumed later by `thread_id`) — in `tests/test_graph.py`.

---

## Repo map

```
src/glassbox_agent/
  graph.py      LangGraph StateGraph: 9 nodes, 3 routers, interrupt()-based HITL
  state.py      AgentState — the typed channel schema every node reads/writes
  policy.py     single-vs-multi escalation rules + when to ask a human
  rag.py        retrieve-then-rerank over a 6-doc in-memory corpus
  tools.py      pydantic-validated tools; calculator (safe), send_email (risky)
  trace.py      per-node trace events + grounded/helpful/accurate scorecard
  llm.py        LLM protocol; FakeLLM (offline) and AnthropicLLM (Claude)
  app.py        run / resume wrapper over the compiled graph
  __main__.py   CLI: --demo, --mermaid, --backend, or a single task string
docs/DESIGN.md  the architectural argument and its trade-offs
examples/run_demo.py  library-level walkthrough incl. a real pause-and-resume
tests/          17 offline tests across graph, policy, RAG, and tools
```

The reasoning behind these choices — and what was deliberately left out — is in
[`docs/DESIGN.md`](docs/DESIGN.md).

---

## Limitations / what this is not

- **`FakeLLM` is not a language model.** It is a rule-based stand-in that
  deterministically drives every branch of the graph. It makes the *architecture*
  testable; it does not reason. Real reasoning requires the Claude backend.
- **Retrieval is lexical, not semantic.** Term frequency plus coverage and proximity
  over 6 in-memory documents. No embeddings, no vector store, no cross-encoder — the
  two-stage interface is the point, and a real retriever drops in behind it.
- **The scorecard is a heuristic, not an eval suite.** Grounding is lexical overlap
  between answer and evidence. It catches answers with no support; it will not catch
  a fluent, well-cited, subtly wrong one.
- **HITL does not survive a restart.** The graph compiles with `MemorySaver`, so
  paused threads live in-process only. Durable escalation needs a SQLite/Postgres
  checkpointer.
- **The coordination tax is measured, not benchmarked.** It counts extra retrievals
  on the current run. It is not a token or latency comparison against a production
  multi-agent system.

---

## License

MIT — see [`LICENSE`](LICENSE).
