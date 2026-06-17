"""Open-weight model registry and loader.

Two tiers:
  * LOCAL  — loaded via transformers; full activations, attentions, MLP hooks available.
  * REMOTE — accessed by API; only token-level logits/probabilities (when exposed) and text
             outputs are observable.  These models still participate in the judge council and
             coarse-grained tracing, but cannot be opened up internally.

Adding a new model is a one-liner in REGISTRY: give it the architecture family so the tracer
knows where the residual / MLP / attention modules live.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

from .config import resolve_device, resolve_dtype

Tier = Literal["local", "remote"]
Family = Literal["gpt2", "llama", "mistral", "qwen", "gemma", "neox", "phi", "generic"]


@dataclass(frozen=True)
class ModelInfo:
    hf_id: str
    family: Family
    tier: Tier
    notes: str = ""


# Curated open-weight models.  This is a hint registry — the loader will still try to load
# anything HF AutoModel can open, falling back to family="generic" with reduced trace depth.
REGISTRY: dict[str, ModelInfo] = {
    # Tiny / dev — runs on a Mac in seconds.
    "gpt2":              ModelInfo("gpt2", "gpt2", "local", "117M, fits anywhere"),
    "distilgpt2":        ModelInfo("distilgpt2", "gpt2", "local", "82M"),
    "EleutherAI/pythia-160m":      ModelInfo("EleutherAI/pythia-160m", "neox", "local"),
    "EleutherAI/pythia-1.4b":      ModelInfo("EleutherAI/pythia-1.4b", "neox", "local"),

    # Small open-weights — usable on a single consumer GPU / MPS w/ fp16.
    "google/gemma-2-2b":           ModelInfo("google/gemma-2-2b", "gemma", "local"),
    "google/gemma-2-2b-it":        ModelInfo("google/gemma-2-2b-it", "gemma", "local"),
    "Qwen/Qwen2.5-1.5B-Instruct":  ModelInfo("Qwen/Qwen2.5-1.5B-Instruct", "qwen", "local"),
    "Qwen/Qwen2.5-3B-Instruct":    ModelInfo("Qwen/Qwen2.5-3B-Instruct", "qwen", "local"),
    "microsoft/Phi-3-mini-4k-instruct": ModelInfo("microsoft/Phi-3-mini-4k-instruct", "phi", "local"),

    # Mid-size — A100 / 24GB GPU territory.
    "meta-llama/Meta-Llama-3.1-8B-Instruct":
        ModelInfo("meta-llama/Meta-Llama-3.1-8B-Instruct", "llama", "local"),
    "mistralai/Mistral-7B-Instruct-v0.3":
        ModelInfo("mistralai/Mistral-7B-Instruct-v0.3", "mistral", "local"),
    "Qwen/Qwen2.5-7B-Instruct":   ModelInfo("Qwen/Qwen2.5-7B-Instruct", "qwen", "local"),

    # Large open-weights only practical via API.
    "moonshotai/Kimi-K2-Instruct":
        ModelInfo("moonshotai/Kimi-K2-Instruct", "generic", "remote", "MoE, ~1T params"),
    "MiniMaxAI/MiniMax-Text-01":
        ModelInfo("MiniMaxAI/MiniMax-Text-01", "generic", "remote", "MoE, ~456B"),
    "deepseek-ai/DeepSeek-V3":
        ModelInfo("deepseek-ai/DeepSeek-V3", "generic", "remote"),
    "mistralai/Mixtral-8x22B-Instruct-v0.1":
        ModelInfo("mistralai/Mixtral-8x22B-Instruct-v0.1", "mistral", "remote"),
}


@dataclass
class ModelHandle:
    """Loaded local model + tokenizer + family metadata."""
    info: ModelInfo
    model: object        # transformers.PreTrainedModel
    tokenizer: object    # transformers.PreTrainedTokenizer
    device: str
    dtype: object

    @property
    def family(self) -> Family:
        return self.info.family

    @property
    def num_layers(self) -> int:
        cfg = self.model.config
        for key in ("num_hidden_layers", "n_layer", "num_layers"):
            if hasattr(cfg, key):
                return getattr(cfg, key)
        raise AttributeError("could not determine number of layers")

    @property
    def hidden_size(self) -> int:
        cfg = self.model.config
        for key in ("hidden_size", "n_embd", "d_model"):
            if hasattr(cfg, key):
                return getattr(cfg, key)
        raise AttributeError("could not determine hidden size")

    def layer_modules(self) -> list:
        """Return the list of transformer blocks for hook registration."""
        m = self.model
        for path in ("model.layers", "transformer.h", "gpt_neox.layers", "model.decoder.layers"):
            obj = m
            ok = True
            for part in path.split("."):
                if not hasattr(obj, part):
                    ok = False
                    break
                obj = getattr(obj, part)
            if ok:
                return list(obj)
        raise AttributeError(f"could not locate transformer blocks for {self.info.hf_id}")

    def mlp_down_proj(self, layer_idx: int):
        """Return (W_down weight tensor, neuron-axis dim).  W_down is the MLP output projection;
        each row corresponds to one MLP neuron's contribution to the residual stream."""
        block = self.layer_modules()[layer_idx]
        for path in ("mlp.down_proj", "mlp.c_proj", "mlp.fc_out", "mlp.dense_4h_to_h"):
            obj = block
            ok = True
            for part in path.split("."):
                if not hasattr(obj, part):
                    ok = False
                    break
                obj = getattr(obj, part)
            if ok:
                return obj
        raise AttributeError(f"could not locate MLP down-projection in layer {layer_idx}")

    def unembed(self):
        """Final logit matrix (vocab × hidden)."""
        m = self.model
        if hasattr(m, "lm_head"):
            return m.lm_head
        if hasattr(m, "embed_out"):
            return m.embed_out
        raise AttributeError("no lm_head / embed_out found")


def load_model(hf_id: Optional[str] = None, device: str = "auto", dtype: str = "auto") -> ModelHandle:
    """Load any open-weight causal LM from HuggingFace.  Falls back to family='generic' if unknown."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .config import get_settings

    s = get_settings()
    hf_id = hf_id or s.model
    info = REGISTRY.get(hf_id, ModelInfo(hf_id, "generic", "local"))
    if info.tier != "local":
        raise ValueError(
            f"{hf_id} is registered as remote-only.  Use it as a council judge instead, "
            f"or run it on dedicated infra and point this loader there."
        )

    dev = resolve_device(device if device != "auto" else s.device)
    dt = resolve_dtype(dtype if dtype != "auto" else s.dtype, dev)

    tok = AutoTokenizer.from_pretrained(hf_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        hf_id,
        torch_dtype=dt,
        attn_implementation="eager",   # required for output_attentions on most archs
    )
    model.to(dev)
    model.eval()
    return ModelHandle(info=info, model=model, tokenizer=tok, device=dev, dtype=dt)
