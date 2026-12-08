# show-your-work

**AI systems that return their evidence with every answer.** Three independent projects, one idea:
an answer you cannot inspect is an answer you cannot debug.

| Folder | What it is | Stack | Runs offline |
|---|---|---|---|
| [`rag/`](rag/) | A RAG service and in-browser demo that grades every answer (grounded, helpful, accurate) and cites the text it used | Python (FastAPI), plain JS | Yes, no API key |
| [`agent/`](agent/) | A LangGraph agent that ships the evidence, tool calls and a grounding score with each answer, and stops for human approval on high-impact tools | Python, LangGraph | Yes, no API key |
| [`interpretability/`](interpretability/) | A layer over open-weight LLMs that traces each inference (logit lens, attribution, attention) and has LLM judges explain it | Python, PyTorch, Transformers | Needs model weights |

Each folder is self-contained: its own README, dependencies and tests. Nothing is shared between
them at import level.

## Try it in Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sugeerth/show-your-work/blob/main/examples/quickstart.ipynb)

[`examples/quickstart.ipynb`](examples/quickstart.ipynb) runs the `rag` pipeline and the `agent` demo on a free Colab CPU in about a minute, with no API key.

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
