# show-your-work

[![ci](https://github.com/sugeerth/show-your-work/actions/workflows/ci.yml/badge.svg)](https://github.com/sugeerth/show-your-work/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sugeerth/show-your-work/blob/main/examples/quickstart.ipynb)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**AI systems that return their evidence with every answer.** Three independent projects, one idea:
an answer you cannot inspect is an answer you cannot debug.

## See it in one minute

Open the notebook above on a free Colab CPU. No API key, no GPU. It asks a product manual a
question and prints the answer with its grade:

```text
The Northwind One home robot includes a limited warranty valid for 24 months from the
date of purchase. [1] The warranty covers manufacturing defects in materials and workmanship. [1]

groundedness  1.0
helpfulness   0.83
accuracy      1.0
coverage      0.67

[1] Warranty Policy  score=0.339  rerank=0.525
[2] Warranty Policy  score=0.130  rerank=0.4094
```

Then it runs the agent through four scenarios and prints the trace of each.

## How the parts fit

```mermaid
flowchart LR
    Q[Question] --> R["rag/ retrieve and rerank"] --> A[Answer] --> S["Scorecard and citations"]
    T[Task] --> G["agent/ plan, tools, human approval"] --> X["Trace and grounding score"]
    P[Prompt] --> I["interpretability/ logit lens, attribution"] --> J["Judged explanation"]
```

Three levels of the same promise: the retrieval layer shows which text it used, the agent shows
which steps it took, and the interpretability layer shows what happened inside the model.

## What's inside

| Folder | What it is | Stack | Runs offline |
|---|---|---|---|
| [`rag/`](rag/) | A RAG service and in-browser demo that grades every answer (grounded, helpful, accurate) and cites the text it used | Python (FastAPI), plain JS | Yes, no API key |
| [`agent/`](agent/) | A LangGraph agent that ships the evidence, tool calls and a grounding score with each answer, and stops for human approval on high-impact tools | Python, LangGraph | Yes, no API key |
| [`interpretability/`](interpretability/) | A layer over open-weight LLMs that traces each inference (logit lens, attribution, attention) and has LLM judges explain it | Python, PyTorch, Transformers | Needs model weights |

Each folder is self-contained: its own README, dependencies and tests. Nothing is shared between
them at import level.

## Run the tests

```bash
# rag: shared JS core, then the Python service
cd rag && npm test
cd service && python3 -m pip install -r requirements.txt && python3 -m pytest -q

# agent
cd agent && pip install -e ".[dev]" && pytest -q && python -m glassbox_agent --demo

# interpretability (downloads gpt2; tests skip if torch is not installed)
cd interpretability && pip install -e ".[dev]" && pytest -q
```

CI (`.github/workflows/ci.yml`) runs the `rag` and `agent` suites on every pull request. The
`interpretability` tests need PyTorch and a model download, so they are not in CI.

## Where this came from

This repo combines three earlier repos, with their commit history preserved under each folder:

| Folder | Original repo |
|---|---|
| `rag/` | `sugeerth/glass-box-rag` |
| `agent/` | `sugeerth/langgraph-glassbox-agent` |
| `interpretability/` | `sugeerth/glassbox-interpretability` |

## License

MIT. See [LICENSE](LICENSE).
