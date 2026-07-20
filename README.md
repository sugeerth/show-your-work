# Glass-Box RAG

**A Generative-AI RAG service where every stage is observable — and every answer grades itself.**

Vector DB + embeddings + generation, with an **eval layer** on top: each response ships a
per-response scorecard for **groundedness**, **helpfulness**, and **accuracy**, plus **citations**
back to the exact retrieved chunks. That eval layer is the part interviewers actually care about
when you say "RAG" — so it's front and center here, not an afterthought.

🔗 **Live demo (runs entirely in your browser):** https://sugeerth.github.io/glass-box-rag/

```
query
  │
  ▼
 CHUNK ─▶ EMBED ─▶ VECTOR STORE ─▶ RETRIEVE ─▶ RERANK ─▶ AUGMENT ─▶ GENERATE ─▶ EVAL ─▶ response
 overlap  Embed 4   cosine/HNSW    top-k       Rerank 4  sys+ctx+q   Grok 4.3 /  grounded/
 window   (multi-   recall                     (cross-   +citations  Nemotron    helpful/
          modal)                               encoder)                          accurate
                                                                                    │
                              per-response scorecard + citations back to chunks ◀───┘
```

## Two layers, one pipeline

| | Live browser demo (`index.html`) | Service backend (`service/`) |
|---|---|---|
| Embeddings | MiniLM in-browser (transformers.js) | **Cohere Embed 4** (multimodal) |
| Rerank | local cross-encoder stand-in | **Cohere Rerank 4** |
| Generation | extractive, grounded | **xAI Grok 4.3** / **NVIDIA Nemotron 3 Nano Omni** |
| TTS | browser SpeechSynthesis | **xAI Voice** |
| Eval | groundedness / helpfulness / accuracy | same metrics, NLI-backed groundedness |

Both layers share the **same pipeline logic** (`js/rag-core.js` ↔ `service/rag_core.py`), verified to
behave identically by their test suites. Only the providers differ — the demo is keyless so anyone
can try it; the service swaps in real models when keys are present and **falls back to local
encoders when they're not**, so CI runs fully offline.

## The eval layer (the point)

Every answer returns a scorecard:

- **Groundedness / faithfulness** — for each answer sentence, is it supported by the *cited* chunks?
  (demo: token overlap ≥ 50%; service: NLI entailment). Catches hallucinations even when the answer
  *sounds* right.
- **Helpfulness** — does the answer actually address the question? Blends query-term coverage,
  presence of citations, and substance; a bare refusal scores lower.
- **Accuracy** — token-F1 vs a gold answer when available; otherwise **citation precision** (did the
  model cite the strongest-retrieved chunks?).

They're scored **separately on purpose**: an answer can be *grounded but unhelpful* (quotes the wrong
policy) or *helpful but ungrounded* (right vibe, invented details). A single "quality" number hides
exactly the failure you need to catch.

## Run the service

```bash
cd service
pip install -r requirements.txt
uvicorn app:app --reload            # http://localhost:8000/docs
```

Query it (works with **zero** API keys — local fallback):

```bash
curl -s localhost:8000/query -H 'content-type: application/json' \
  -d '{"question":"How long is the warranty and what does it cover?"}' | jq
```

```jsonc
{
  "answer": "The Northwind One ... valid for 24 months ... [1] ... covers manufacturing defects. [1]",
  "citations": [1],
  "scorecard": { "groundedness": 1.0, "helpfulness": 0.83, "accuracy": 0.4, ... },
  "retrieved": [ { "id": "warranty#0", "doc_title": "Warranty Policy", "score": ..., "rerank_score": ... } ],
  "providers": { "embeddings": "local-lexical", "generator": "local-extractive", ... }
}
```

Enable real providers by copying `service/.env.example` → `service/.env` and adding any of:
`COHERE_API_KEY` (Embed 4 + Rerank 4), `XAI_API_KEY` (Grok 4.3 + Voice), `NVIDIA_API_KEY` (Nemotron).

### Docker

```bash
cd service && docker build -t glass-box-rag . && docker run -p 8000:8000 glass-box-rag
```

## Test

```bash
npm test                       # 14 JS core tests (browser pipeline)
node test/dom-smoke.mjs        # headless front-end render check
cd service && pytest -q        # 6 service tests (keyless)
```

## Repo layout

```
index.html            live glass-box demo (GitHub Pages)
js/rag-core.js        shared pipeline primitives (chunk/embed/retrieve/rerank/generate/eval)
js/embeddings.js      in-browser MiniLM + lexical fallback
js/app.js             UI: renders every stage + the scorecard
service/
  app.py              FastAPI: /query /ingest /tts /health
  pipeline.py         RAGPipeline orchestration
  rag_core.py         Python mirror of rag-core.js (keyless)
  providers.py        Cohere / xAI / NVIDIA adapters + local fallbacks
  knowledge.json      sample corpus
  test_pipeline.py    pytest (offline)
```

## Design notes for the curious (and for interviews)

- **Two-stage retrieval.** First stage is cheap, high-recall bi-encoder vector search (grab ~8
  candidates). Second stage is an expensive, high-precision **cross-encoder** reranker that reads each
  (query, chunk) pair jointly. In the demo you can watch chunks move ▲/▼ and get dropped.
- **Bi-encoder embeddings** are computed once over the corpus and cached — that's what makes retrieval
  fast and is why chunk size / top-k are tunable knobs (sliders in the demo).
- **Scaling.** Swap the flat cosine index for HNSW/IVF for sub-linear ANN search; embeddings stay
  cached; only rerank + generation are per-query.
- **Failure modes monitored:** retrieval miss (low recall → chunking/embedding), context dilution (too
  many chunks → generator loses the answer), ungrounded generation (low groundedness with healthy
  retrieval → prompt/model).

MIT licensed. Built by [@sugeerth](https://github.com/sugeerth).
