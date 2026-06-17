"""Forward-pass tracing for any HuggingFace causal LM.

Captures, for every generated token:
  * top-k logits and probabilities
  * residual stream after every transformer block
  * attention weights (per head, per layer)
  * MLP intermediate activations (per layer) — used downstream by direct neuron attribution
  * "logit lens" — the residual stream at every layer projected through the unembedding matrix,
    which lets you watch the model's running guess evolve through depth

This is the ground-truth observable that every other module (attribution, hallucination,
council) consumes.  Keep it strict: no semantic interpretation in here.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from typing import Optional

import torch

from .models import ModelHandle


@dataclass
class StepTrace:
    """Trace of one generation step (one token produced)."""
    token_id: int
    token_str: str
    top_token_ids: list[int]
    top_token_strs: list[str]
    top_probs: list[float]
    entropy: float
    # residual_per_layer[L] = vector at the last position before layer L+1; shape (hidden,)
    residual_per_layer: list[list[float]] = field(default_factory=list)
    # attention_per_layer[L]: (heads, seq, seq) for the last position only — collapsed to
    # (heads, seq) showing attention paid by the new token to each prior token
    attention_to_context: list[list[list[float]]] = field(default_factory=list)
    # mlp_activation_per_layer[L]: intermediate activation vector at the last position; shape (d_ff,)
    mlp_activation_per_layer: list[list[float]] = field(default_factory=list)
    # logit_lens_per_layer[L] = top-k tokens decoded from residual at layer L
    logit_lens_per_layer: list[dict] = field(default_factory=list)


@dataclass
class Trace:
    prompt: str
    prompt_token_ids: list[int]
    prompt_tokens: list[str]
    completion: str
    completion_token_ids: list[int]
    completion_tokens: list[str]
    steps: list[StepTrace]
    model_id: str
    family: str
    num_layers: int
    hidden_size: int


class _Hooks:
    """Forward hooks that capture MLP intermediates per layer."""
    def __init__(self, handle: ModelHandle):
        self.handle = handle
        self.mlp_act: dict[int, torch.Tensor] = {}
        self._handles: list = []

    def install(self):
        for i, block in enumerate(self.handle.layer_modules()):
            mlp = getattr(block, "mlp", None)
            if mlp is None:
                continue
            # Hook the down-projection's *input*: that's the post-activation MLP intermediate.
            down = None
            for name in ("down_proj", "c_proj", "fc_out", "dense_4h_to_h"):
                if hasattr(mlp, name):
                    down = getattr(mlp, name)
                    break
            if down is None:
                continue

            def make(idx):
                def hook(_module, inputs, _output):
                    x = inputs[0]
                    self.mlp_act[idx] = x.detach()
                return hook

            self._handles.append(down.register_forward_hook(make(i)))

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self.mlp_act.clear()


class Tracer:
    """High-level trace driver.  One call → one fully-instrumented generation."""

    def __init__(self, handle: ModelHandle, top_k: int = 5, lens_top_k: int = 3):
        self.h = handle
        self.top_k = top_k
        self.lens_top_k = lens_top_k

    @torch.no_grad()
    def run(self, prompt: str, max_new_tokens: int = 32, temperature: float = 0.0) -> Trace:
        tok = self.h.tokenizer
        model = self.h.model
        device = self.h.device

        encoded = tok(prompt, return_tensors="pt").to(device)
        input_ids = encoded["input_ids"]
        attention_mask = encoded.get("attention_mask")

        prompt_ids = input_ids[0].tolist()
        prompt_tokens = tok.convert_ids_to_tokens(prompt_ids)

        steps: list[StepTrace] = []
        completion_ids: list[int] = []

        unembed = self.h.unembed()

        eos_ids = set()
        if tok.eos_token_id is not None:
            eos_ids.add(tok.eos_token_id)

        for _ in range(max_new_tokens):
            hooks = _Hooks(self.h)
            hooks.install()
            try:
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                    output_attentions=True,
                    use_cache=False,
                )
            finally:
                # Read the captured MLP activations before removing hooks.
                mlp_snapshot = {k: v.clone() for k, v in hooks.mlp_act.items()}
                hooks.remove()

            logits = outputs.logits[:, -1, :]  # (1, vocab)
            if temperature > 0:
                probs = torch.softmax(logits / max(temperature, 1e-6), dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
            else:
                probs = torch.softmax(logits, dim=-1)
                next_id = torch.argmax(probs, dim=-1, keepdim=True)

            top_p, top_i = torch.topk(probs[0], self.top_k)
            ent = -(probs[0] * (probs[0] + 1e-12).log()).sum().item()

            # logit lens at every layer (last position)
            lens: list[dict] = []
            for hs in outputs.hidden_states:  # length = num_layers + 1 (incl. embeddings)
                last = hs[0, -1]
                # Some models tie embeddings — call lm_head explicitly
                lens_logits = unembed(last.to(unembed.weight.dtype) if hasattr(unembed, "weight") else last)
                lens_probs = torch.softmax(lens_logits, dim=-1)
                lp, li = torch.topk(lens_probs, self.lens_top_k)
                lens.append({
                    "tokens": tok.convert_ids_to_tokens(li.tolist()),
                    "probs":  [float(x) for x in lp.tolist()],
                })

            # residual stream at last position, per block output
            residuals = [hs[0, -1].float().cpu().tolist() for hs in outputs.hidden_states]

            # attention paid by the *new* token to context, per layer
            atts: list[list[list[float]]] = []
            for a in outputs.attentions:  # each: (1, heads, seq, seq)
                atts.append(a[0, :, -1, :].float().cpu().tolist())

            mlp_acts = []
            for i in range(self.h.num_layers):
                if i in mlp_snapshot:
                    mlp_acts.append(mlp_snapshot[i][0, -1].float().cpu().tolist())
                else:
                    mlp_acts.append([])

            tid = int(next_id.item())
            step = StepTrace(
                token_id=tid,
                token_str=tok.decode([tid]),
                top_token_ids=[int(x) for x in top_i.tolist()],
                top_token_strs=[tok.decode([int(x)]) for x in top_i.tolist()],
                top_probs=[float(x) for x in top_p.tolist()],
                entropy=ent,
                residual_per_layer=residuals,
                attention_to_context=atts,
                mlp_activation_per_layer=mlp_acts,
                logit_lens_per_layer=lens,
            )
            steps.append(step)
            completion_ids.append(tid)

            input_ids = torch.cat([input_ids, next_id], dim=-1)
            if attention_mask is not None:
                attention_mask = torch.cat(
                    [attention_mask, torch.ones((1, 1), device=device, dtype=attention_mask.dtype)],
                    dim=-1,
                )
            if tid in eos_ids:
                break

        completion_tokens = tok.convert_ids_to_tokens(completion_ids)
        completion = tok.decode(completion_ids, skip_special_tokens=True)

        return Trace(
            prompt=prompt,
            prompt_token_ids=prompt_ids,
            prompt_tokens=prompt_tokens,
            completion=completion,
            completion_token_ids=completion_ids,
            completion_tokens=completion_tokens,
            steps=steps,
            model_id=self.h.info.hf_id,
            family=self.h.family,
            num_layers=self.h.num_layers,
            hidden_size=self.h.hidden_size,
        )


def summarize_trace(trace: Trace, max_steps: int = 8) -> dict:
    """Compact JSON-friendly summary suitable for sending to LLM judges."""
    out = {
        "model": trace.model_id,
        "family": trace.family,
        "num_layers": trace.num_layers,
        "completion": trace.completion,
        "n_generated": len(trace.steps),
        "steps": [],
    }
    for s in trace.steps[:max_steps]:
        out["steps"].append({
            "token": s.token_str,
            "entropy": round(s.entropy, 3),
            "top": list(zip(s.top_token_strs, [round(p, 3) for p in s.top_probs])),
            "lens_path": [
                {"layer": L, "top": list(zip(d["tokens"], [round(p, 3) for p in d["probs"]]))}
                for L, d in enumerate(s.logit_lens_per_layer)
                if L % max(1, len(s.logit_lens_per_layer) // 6) == 0
            ],
        })
    return out
