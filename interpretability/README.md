# interpretabile

A universal **glass-box layer** that sits on top of any open-weight LLM and produces, for
every inference, a multi-level, evaluator-judged explanation:

```
 prompt ─► tokens ─► residual stream ─► MLP neurons ─► attention heads ─►
   logit lens (per layer) ─► top-k logits ─► output
                                            │
                                            ▼
                              council of LLM judges
                                            │
                                            ▼
                                      synthesis
```

For models you trained yourself (using the included Kaggle T4×2 notebook), the analysis
also bridges every surfaced neuron back to the **training events that shaped it most** —
training step, GPU rank, batch hash, loss, dataset indices.

## Honest framing

What this delivers:

- **Faithful inference trace**: per-token logits, residual stream, attention weights, and
  MLP activations at every layer, captured via forward hooks.
- **Direct logit attribution**: which MLP neurons and attention heads moved the chosen
  token's logit, computed by projecting each component's contribution through the
  unembedding matrix.
- **Logit lens** at every layer — watch the model's running guess evolve through depth.
- **Hallucination probes** that combine three independent signals: confidence, semantic
  entropy across N samples (Farquhar et al. 2024), and layer-wise crystallization delay.
- **Council of judges**: pluggable open-weight evaluators (Llama-3.1-70B, Mixtral, Qwen,
  Kimi-K2, MiniMax, ...) via OpenRouter / Together / HF Inference / locally loaded.
- **Training provenance** for self-trained models — the Kaggle notebook emits a JSONL with
  per-step `(step, gpu_rank, batch_indices, batch_hash, grad_norms, top-changed-rows)` and
  the analysis pipeline joins surfaced neurons against it.
- **Agentic orchestration**: a routing policy that decides which probes to run based on
  what's been observed (high-confidence, well-crystallized answers skip the expensive
  hallucination probe).

What this does **not** deliver, despite what aggressive marketing might claim:

- A *true* one-to-one mapping from neuron to meaning (representations are distributed).
- A causal "this neuron caused this token" claim (use activation patching for causal
  questions; we ship faithful direct attribution, which is correlational).
- GPU-kernel-level provenance for public open-weight models (training logs don't exist).
- Exact training-data attribution (`top_changed_rows` is a sketch, not a full update
  history; rows updated early can be overwritten later).

## Install

```bash
cd interpretabile
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
cp .env.example .env   # edit to add judge API keys / model selection
```

## Use

### CLI

```bash
interpretabile info
interpretabile models                        # list registered open-weight models
interpretabile analyze "What is the capital of Australia?"
interpretabile trace "2 + 2 ="              # raw JSON trace
interpretabile serve --port 8000             # FastAPI server
```

### API

```bash
curl -s -X POST localhost:8000/analyze \
    -H 'content-type: application/json' \
    -d '{"prompt": "Write one true sentence about the moon."}' | jq
```

Endpoints: `/analyze`, `/trace`, `/hallucinate`, `/judge`, `/provenance`, `/models`.

### Python

```python
from interpretabile import Orchestrator
o = Orchestrator()
result = o.analyze("Who painted the ceiling of the Sistine Chapel?")
print(result.synthesis)
```

## Models

Two tiers in `models.py::REGISTRY`:

- **Local** (full internal trace): GPT-2, Pythia, Gemma 2, Qwen 2.5, Phi-3, Llama 3.1 8B,
  Mistral 7B — anything `AutoModelForCausalLM` can open.  Set with
  `INTERPRETABILE_MODEL=<hf-id>`.
- **Remote** (text-only, judge-side): Kimi-K2, MiniMax-Text-01, DeepSeek-V3,
  Mixtral-8x22B, etc.  Use these as council judges via OpenRouter / Together.

The default is `gpt2` so this runs on a laptop with no setup.  Bump to a 7B model on
GPU/MPS for serious experiments.

## Council of judges

Configure any subset in `.env`:

```bash
OPENROUTER_API_KEY=...
OPENROUTER_JUDGES=meta-llama/llama-3.1-70b-instruct,mistralai/mistral-large,qwen/qwen-2.5-72b-instruct
```

Each judge sees the prompt, the answer, the trace summary, the attribution, and the
hallucination probe, and returns a structured verdict.  The council surfaces both the
mean (consensus) and the standard deviation across judges (disagreement) — disagreement
is in practice the strongest signal of unreliability.

## Training provenance (Kaggle T4×2)

The pipeline becomes *truly* end-to-end when the model itself is trained with full
provenance.  Open `notebooks/kaggle_train_provenance.ipynb` in Kaggle, attach a T4×2
accelerator, run all cells.  It produces:

- `/kaggle/working/output/` — the trained model in HF format.
- `/kaggle/working/provenance.jsonl` — one record per optimizer step on every GPU.

Download both, then locally:

```bash
INTERPRETABILE_MODEL=/path/to/output \
INTERPRETABILE_PROVENANCE_PATH=/path/to/provenance.jsonl \
interpretabile analyze "Once upon a time"
```

The synthesis section now includes a **TRAINING PROVENANCE** block: each surfaced neuron
is joined against the events where it was most strongly updated, exposing the step, GPU
rank, batch hash, and loss at the time.

## Layout

```
src/interpretabile/
  config.py           env-driven settings + device/dtype resolution
  models.py           open-weight model registry + loader
  trace.py            forward-hook tracer (residual / attention / MLP / lens)
  attribution.py      direct logit attribution (top neurons, top heads, lens path)
  hallucination.py    confidence + semantic entropy + layer divergence
  judges.py           council, pluggable backends (OpenRouter/Together/HF/local)
  provenance.py       training-event index for self-trained models
  agent.py            orchestrator (tool-using loop, deterministic policy)
  api.py              FastAPI surface
  cli.py              typer CLI
notebooks/
  kaggle_train_provenance.ipynb     T4×2 training with per-step provenance
examples/
  analyze.py
tests/
  test_smoke.py       runs the full pipeline on gpt2 in CI
```

## Tests

```bash
pip install -e '.[dev]'
pytest tests/ -q
```

The smoke tests load gpt2 on CPU and exercise: trace shapes, attribution structure,
hallucination report, orchestrator end-to-end, provenance round trip.
