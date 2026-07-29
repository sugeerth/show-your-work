# glass-box-rag

**A RAG service that returns a grade with every answer — how grounded it is, how helpful it is, how accurate it is — plus citations back to the exact text it used.**

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-15%20node%20%2B%206%20pytest-brightgreen)
![API keys](https://img.shields.io/badge/API%20keys-optional-lightgrey)
![Live demo](https://img.shields.io/badge/live%20demo-GitHub%20Pages-2c5282)

**Live demo (runs entirely in your browser, nothing to install):** <https://sugeerth.github.io/glass-box-rag/>

> A normal RAG endpoint returns a paragraph of confident prose and nothing else. You cannot tell whether
> the model read the retrieved chunks or invented the details, whether it answered the question or a
> nearby one, or which of the two failed when a user complains. This service returns the answer *and* a
> per-response scorecard — groundedness, helpfulness, accuracy — scored separately, with citations back
> to the chunks each sentence came from. The retrieved set with both its pre- and post-rerank scores,
> the exact prompt that was sent, and a per-sentence support breakdown all ship in the response payload,
> so a bad answer is debuggable instead of mysterious.

---

## Quickstart

Runs **fully offline with zero API keys**. The default providers are a local hashed-lexical encoder and
an extractive generator, so nothing phones home and CI is deterministic.

```bash
git clone https://github.com/sugeerth/glass-box-rag.git
cd glass-box-rag/service
python3 -m pip install -r requirements.txt
python3 -m uvicorn app:app --port 8000        # http://localhost:8000/docs
```

Ask it something (second terminal):

```bash
curl -s localhost:8000/query -H 'content-type: application/json' \
  -d '{"question":"How long is the warranty and what does it cover?"}' | python3 -m json.tool
```

Expected output — `answer` is truncated here for width, and the full payload also carries `question`,
`prompt`, and `retrieved`, while `scorecard` additionally carries `citations` and a `per_sentence`
support breakdown:

```json
{
  "answer": "The Northwind One home robot includes a limited warranty valid for 24 months from the date of purchase. [1] The warranty covers manufacturing defects in materials and workmanship. [1] ...",
  "citations": [1],
  "scorecard": { "groundedness": 1.0, "helpfulness": 0.83, "accuracy": 1.0, "coverage": 0.67 },
  "providers": {
    "embeddings": "local-lexical",
    "reranker": "local-lexical",
    "generator": "local-extractive",
    "tts": "disabled"
  }
}
```

Other entry points:

| Command | What it does |
|---|---|
| `python3 -m uvicorn app:app --port 8000` | FastAPI service; OpenAPI docs at `/docs` |
| `curl localhost:8000/health` | active providers + index size (`{"chunks":16,"docs":8}`) |
| `npm test` | Node test suite for the shared browser core |
| `node test/dom-smoke.mjs` | headless front-end render check, no browser needed |
| `cd service && python3 -m pytest -q` | service tests, offline |
| `cd service && docker build -t glass-box-rag . && docker run -p 8000:8000 glass-box-rag` | containerised, still keyless |

To use hosted models, copy `service/.env.example` → `service/.env` and set any subset of
`COHERE_API_KEY` (Embed 4 + Rerank 4), `XAI_API_KEY` (Grok 4.3 + Voice), `NVIDIA_API_KEY` (Nemotron 3
Nano Omni). The embed, rerank, and generate adapters each catch their own exceptions and fall back to
the local implementation, so a missing key or a network blip degrades the answer instead of taking the
API down (`service/providers.py`). TTS is the exception: it has no local counterpart, so `POST /tts`
returns **501** when `XAI_API_KEY` is unset.

---

## How it works

```mermaid
flowchart LR
  DOCS[(knowledge.json<br/>8 docs)] --> CH[rag_core.chunk_documents<br/>60w with 15w overlap]
  Q([question]) --> EMB
  CH --> EMB[providers.embeddings<br/>Cohere Embed 4 or local]
  EMB --> RET[rag_core.retrieve<br/>cosine, high-recall pool]
  RET --> RRK[providers.reranker<br/>Cohere Rerank 4 or local]
  RRK --> PR[rag_core.assemble_prompt<br/>numbered context]
  PR --> GEN[providers.generator<br/>Grok 4.3 / Nemotron / extractive]
  GEN --> EV[rag_core.eval_scores]
  RRK -.cited chunks.-> EV
  EV --> OUT([answer + citations + scorecard])
```

**Two-stage retrieval.** `RAGPipeline.query` in `service/pipeline.py` first pulls a cheap, high-recall
candidate pool by cosine search over independently-embedded vectors, then re-scores only that pool.
With `COHERE_API_KEY` set, the second stage is Cohere Rerank 4 — a real cross-encoder that reads each
`(query, chunk)` pair jointly. Keyless, it is `rag_core.rerank`, a lexical stand-in that blends the
dense score with query coverage and match density; same seam, weaker signal. Corpus embeddings are
computed once at `ingest()` and cached, which is what makes the first stage cheap enough to be
wasteful with.

**Provider seam.** `service/providers.py` defines four narrow interfaces — embed / rerank / generate /
tts. Three of them (embed, rerank, generate) have a keyless local implementation plus an optional
hosted one; TTS is hosted-only. Swapping a vendor touches one class, not the pipeline.

**The eval layer, and why three numbers.** `rag_core.eval_scores` scores each response along axes that
fail independently:

| Metric | How it is computed (`service/rag_core.py`) | What a low score means |
|---|---|---|
| **Groundedness** | per answer sentence, the fraction of content tokens found in the **cited** chunks; ≥ 0.5 marks that sentence supported. The score is the fraction of supported sentences | the model is inventing detail — hallucination risk |
| **Helpfulness** | `0.5·query-term coverage + 0.2·has citations + 0.3·length adequacy`, scaled by 0.4 when the answer is an explicit refusal | retrieval was fine, but it answered a different question |
| **Accuracy** | token-F1 against a `gold` answer when one is supplied; else the fraction of citations whose retrieval score beats the median; else it falls back to groundedness | it is quoting real text, just not the right text |

The payload also returns `coverage` — the share of question terms that appear in the answer — which
feeds helpfulness and is exposed separately for debugging.

Collapsing these into one "quality" score hides the interesting failure. An answer can be perfectly
grounded and still wrong for the user — see the battery row under Results, where groundedness is 1.00
and accuracy is 0.43.

**Shared core.** `js/rag-core.js` and `service/rag_core.py` are parallel implementations of the same
primitives — matching chunking, retrieval, rerank, prompt, and scoring logic, with the same defaults
(60-word chunks, 15-word overlap). The JS side adds a few demo-only helpers (`pca2d`, `overlapTerms`)
that have no Python counterpart. Their *numbers* also differ in practice, because the demo is wired
differently: `js/app.js` runs a 55-word chunk slider over its own copy of the corpus (`js/corpus.js`,
11 chunks) and will use MiniLM embeddings when it can load them, whereas the service chunks
`service/knowledge.json` at 60 words into 16 chunks with the hashed-lexical encoder. The demo exists to make
the seven stages visible; the service is the deployable artifact.

---

## Results

Every number below is reproducible from a clean checkout with the command shown.

**Test suites** (offline, no keys):

| Suite | Command | Result |
|---|---|---|
| Shared JS core | `npm test` | 15 passing / 0 failing — 14 unit tests in `test/rag-core.test.js` plus `test/dom-smoke.mjs`, which the runner counts as one |
| Front-end smoke | `node test/dom-smoke.mjs` | all checks pass; 31/31 `js/app.js` selectors resolve to ids in `index.html`; stages 1, 5, 6 and 7 assert rendered output and the run is checked for runtime errors |
| Service | `cd service && python3 -m pytest -q` | 6 passed |

**Scorecards on the shipped corpus** — `service/knowledge.json`, 8 docs → 16 chunks, keyless providers,
via `POST /query`:

| Question | Grounded | Helpful | Accurate | Reading |
|---|---|---|---|---|
| "How long is the warranty and what does it cover?" | 1.00 | 0.83 | 1.00 | clean hit; cited the top-ranked chunk |
| "How long does the battery last on one charge?" *(with `gold`)* | 1.00 | 0.90 | 0.43 | grounded, but padded with off-topic cited text — the failure a single score would hide |
| "What is the capital of France?" | 0.00 | 0.06 | 0.00 | out of corpus; refuses instead of confabulating |

Scores are sensitive to the exact wording, since helpfulness is driven by query-term coverage — asking
the shorter "How long does the battery last?" scores 1.00 / 0.83 / 0.43. Reproduce the middle row
verbatim:

```bash
curl -s localhost:8000/query -H 'content-type: application/json' -d '{
  "question": "How long does the battery last on one charge?",
  "gold": "Up to eight hours of continuous operation, with a three-hour full charge."}' \
  | python3 -c "import sys,json;s=json.load(sys.stdin)['scorecard'];print({k:s[k] for k in ('groundedness','helpfulness','accuracy')})"
```

```
{'groundedness': 1.0, 'helpfulness': 0.9, 'accuracy': 0.43}
```

---

## Repo map

| Path | Purpose |
|---|---|
| `service/app.py` | FastAPI surface: `GET /health`, `POST /query`, `POST /ingest`, `POST /tts` |
| `service/pipeline.py` | `RAGPipeline` — ingest, two-stage retrieval, generate, evaluate |
| `service/rag_core.py` | dependency-free primitives: chunk, embed, retrieve, rerank, prompt, eval |
| `service/providers.py` | Cohere / xAI / NVIDIA adapters behind local-first interfaces |
| `service/knowledge.json` | sample support corpus, 8 documents, used by the service and its tests |
| `js/rag-core.js` | the same primitives in JavaScript — what the browser demo runs |
| `js/corpus.js` | the demo's own copy of the 8-document corpus |
| `js/embeddings.js` | demo encoder: MiniLM via CDN when reachable, hashed-lexical otherwise |
| `index.html`, `js/app.js` | the live demo: renders all seven stages, ending in the scorecard |
| `test/`, `service/test_pipeline.py` | Node and pytest suites, both fully offline |
| `.github/workflows/tests.yml` | runs both suites keyless on push to `main` and on every PR |
| `.github/workflows/pages.yml` | builds and deploys the demo to GitHub Pages on push to `main` |

---

## Limitations / what this is not

- **The scorers are lexical, not semantic — with or without keys.** Groundedness is token overlap against cited
  chunks, not NLI entailment. It catches invented specifics; it will not catch a fluent paraphrase that
  reuses the source vocabulary while reversing the meaning.
- **The default retriever is a flat cosine scan** over a hashed bag-of-words vector — honest and
  dependency-free, not fast at scale. Production would want a trained bi-encoder plus HNSW or IVF.
- **The corpus is a toy.** Eight fictional product-support documents, 16 chunks. The scores above show
  that the eval layer discriminates; they are not a benchmark of retrieval quality.
- **The hosted-provider paths are unexercised in CI.** Tests run keyless by design, so the Cohere, xAI,
  and NVIDIA adapters are covered only through their fallback behaviour.
- **No persistence, auth, or rate limiting.** The index lives in process memory and is rebuilt on
  `/ingest`. This is a reference implementation of an observable pipeline, not a hardened service.

---

## License

MIT — see [`LICENSE`](LICENSE).
