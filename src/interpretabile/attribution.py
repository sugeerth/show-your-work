"""Per-token attribution: which neurons / heads / layers caused this token to be chosen.

The attributions here are *direct logit attribution* (DLA): each component's contribution
to the residual stream is projected through the unembedding and we read off how much it
moved the logit of the chosen token.  This is faithful and cheap — the standard tool from
mechanistic interpretability.

DLA limitations are real and we surface them honestly:
  * Linear approximation — ignores layer-norm scaling effects.
  * Direct paths only — doesn't capture indirect contributions through later layers.
For bigger questions (causal "did this neuron *cause* this output") you need activation
patching, which is a separate, more expensive routine.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from .models import ModelHandle
from .trace import Trace


@dataclass
class NeuronAttribution:
    layer: int
    neuron: int
    activation: float
    contribution: float       # signed contribution to chosen-token logit


@dataclass
class HeadAttribution:
    layer: int
    head: int
    attention_to_context: list[float]
    contribution_proxy: float


@dataclass
class LayerAttribution:
    layer: int
    residual_norm: float
    lens_top_token: str
    lens_top_prob: float
    lens_token_rank: int


def logit_lens(trace: Trace, step_idx: int = -1) -> list[LayerAttribution]:
    """For each layer, what token did the model 'think' was next, ranked vs the chosen token."""
    step = trace.steps[step_idx]
    out: list[LayerAttribution] = []
    chosen = step.token_str
    for L, lens in enumerate(step.logit_lens_per_layer):
        toks = lens["tokens"]
        probs = lens["probs"]
        try:
            rank = toks.index(chosen)
        except ValueError:
            rank = -1
        residual = step.residual_per_layer[L] if L < len(step.residual_per_layer) else []
        norm = float(torch.tensor(residual).norm().item()) if residual else 0.0
        out.append(LayerAttribution(
            layer=L,
            residual_norm=norm,
            lens_top_token=toks[0] if toks else "",
            lens_top_prob=probs[0] if probs else 0.0,
            lens_token_rank=rank,
        ))
    return out


@torch.no_grad()
def top_mlp_neurons(
    handle: ModelHandle,
    trace: Trace,
    step_idx: int = -1,
    layer_idx: Optional[int] = None,
    k: int = 10,
) -> list[NeuronAttribution]:
    """Direct logit attribution from MLP neurons.

    For each neuron j in layer L, contribution to logit(chosen_token) is
        a_j * <W_down[:, j], U[chosen]>
    where a_j is the post-activation MLP intermediate and U is the unembedding row.
    Returns top-k by |contribution| across requested layers.
    """
    step = trace.steps[step_idx]
    chosen_id = step.token_id
    unembed = handle.unembed()
    U = unembed.weight  # (vocab, hidden)
    u_row = U[chosen_id].float()    # (hidden,)

    layers = [layer_idx] if layer_idx is not None else list(range(handle.num_layers))
    cands: list[NeuronAttribution] = []
    for L in layers:
        act = step.mlp_activation_per_layer[L] if L < len(step.mlp_activation_per_layer) else []
        if not act:
            continue
        a = torch.tensor(act, dtype=torch.float32)         # (d_ff,)
        try:
            down = handle.mlp_down_proj(L)
        except AttributeError:
            continue
        W = down.weight.detach().float()                   # (hidden, d_ff) for Linear; transpose-aware below
        # transformers Linear stores weight as (out_features, in_features).  out=hidden, in=d_ff.
        if W.shape[0] != u_row.shape[0]:
            # GPT-2 style Conv1D stores weight (in, out)
            W = W.t() if W.shape[1] == u_row.shape[0] else W
        # contribution per neuron j = a_j * (u_row · W[:, j])
        per_neuron_logit = (u_row @ W).cpu()              # (d_ff,)
        contrib = (a * per_neuron_logit).numpy()
        # top-k by absolute value
        idx = (-abs(contrib)).argsort()[: k]
        for j in idx:
            cands.append(NeuronAttribution(
                layer=L,
                neuron=int(j),
                activation=float(a[j].item()),
                contribution=float(contrib[j]),
            ))

    cands.sort(key=lambda x: abs(x.contribution), reverse=True)
    return cands[:k]


def top_attention_heads(trace: Trace, step_idx: int = -1, k: int = 8) -> list[HeadAttribution]:
    """Surface heads that paid the most concentrated attention to context, per layer.
    Concentration = max(attn) − mean(attn); high concentration ≈ that head 'looked at' something
    specific (often a strong attribution signal, especially for induction / name-mover heads).
    """
    step = trace.steps[step_idx]
    cands: list[HeadAttribution] = []
    for L, layer_attn in enumerate(step.attention_to_context):
        for H, head_attn in enumerate(layer_attn):
            if not head_attn:
                continue
            t = torch.tensor(head_attn)
            score = float((t.max() - t.mean()).item())
            cands.append(HeadAttribution(
                layer=L,
                head=H,
                attention_to_context=head_attn,
                contribution_proxy=score,
            ))
    cands.sort(key=lambda x: x.contribution_proxy, reverse=True)
    return cands[:k]


def attribution_summary(
    handle: ModelHandle,
    trace: Trace,
    step_idx: int = -1,
    k: int = 6,
) -> dict:
    """Compact, judge-friendly attribution payload for a single generated token."""
    step = trace.steps[step_idx]
    lens = logit_lens(trace, step_idx)
    # Find layer where the chosen token first reached top-1 in the lens
    crystallized_at: Optional[int] = None
    for L, la in enumerate(lens):
        if la.lens_top_token == step.token_str:
            crystallized_at = L
            break

    return {
        "token": step.token_str,
        "entropy": round(step.entropy, 3),
        "top_alternatives": list(zip(step.top_token_strs, [round(p, 3) for p in step.top_probs])),
        "crystallized_at_layer": crystallized_at,
        "lens_path": [
            {"layer": la.layer, "top": la.lens_top_token, "p": round(la.lens_top_prob, 3)}
            for la in lens
        ],
        "top_mlp_neurons": [
            {"layer": n.layer, "neuron": n.neuron, "act": round(n.activation, 3),
             "contrib": round(n.contribution, 3)}
            for n in top_mlp_neurons(handle, trace, step_idx, k=k)
        ],
        "top_heads": [
            {"layer": h.layer, "head": h.head, "concentration": round(h.contribution_proxy, 3)}
            for h in top_attention_heads(trace, step_idx, k=k)
        ],
    }
