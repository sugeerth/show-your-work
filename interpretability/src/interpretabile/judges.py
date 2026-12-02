"""Council of LLM judges.

Each judge sees:
  * the original prompt
  * the model's answer
  * a compact summary of the inference trace (top-token alternatives, lens path,
    top neurons/heads, hallucination probe)

and returns a structured verdict:
  {
    factuality:        0..1,
    reasoning_quality: 0..1,
    confidence:        0..1,
    explanation_faithfulness: 0..1,   # does the trace explanation match the answer
    failure_modes:     [...],
    critique:          str
  }

Backends are pluggable.  We ship four:
  * OpenRouter   — broadest open-weight catalog (Llama, Mixtral, Qwen, Kimi, MiniMax, ...)
  * Together     — open-weight serving
  * HF Inference — HuggingFace serverless
  * Local        — load via transformers (the same loader as the main model)

Disagreement between judges is the single most reliable hallucination signal in practice,
so the council surfaces variance, not just the mean.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Optional

import httpx

from .config import Settings, get_settings


JUDGE_SYSTEM = (
    "You are a rigorous, calibrated evaluator of another language model's output. "
    "You receive: the user prompt, the model's answer, a compact trace summary "
    "(top-k alternatives per generated token, logit-lens path through layers, the most "
    "active MLP neurons and attention heads, and a hallucination probe). "
    "Score the answer on four 0..1 dimensions and identify failure modes. "
    "Be concise, calibrated, and willing to disagree with the model."
)

JUDGE_RUBRIC = """\
Return STRICT JSON ONLY in this schema:
{
  "factuality": <0..1>,
  "reasoning_quality": <0..1>,
  "confidence": <0..1>,
  "explanation_faithfulness": <0..1>,
  "failure_modes": ["overgeneralization" | "weak_grounding" | "feature_conflict" |
                    "prompt_ambiguity" | "stale_knowledge" | "logical_error" | "none", ...],
  "critique": "<<=2 sentences>"
}"""


@dataclass
class Verdict:
    judge: str
    backend: str
    factuality: float
    reasoning_quality: float
    confidence: float
    explanation_faithfulness: float
    failure_modes: list[str]
    critique: str
    raw: str = ""


@dataclass
class CouncilVerdict:
    verdicts: list[Verdict]
    consensus: dict
    disagreement: dict
    failure_modes: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "verdicts": [v.__dict__ for v in self.verdicts],
            "consensus": self.consensus,
            "disagreement": self.disagreement,
            "failure_modes": self.failure_modes,
        }


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------

def _build_user_message(prompt: str, answer: str, trace_summary: dict,
                        attribution_summary: Optional[dict],
                        hallucination_summary: Optional[dict]) -> str:
    parts = [
        "USER PROMPT:",
        prompt.strip(),
        "",
        "MODEL ANSWER:",
        answer.strip(),
        "",
        "TRACE SUMMARY:",
        json.dumps(trace_summary, indent=2)[:6000],
    ]
    if attribution_summary is not None:
        parts += ["", "ATTRIBUTION (last token):",
                  json.dumps(attribution_summary, indent=2)[:4000]]
    if hallucination_summary is not None:
        parts += ["", "HALLUCINATION PROBE:",
                  json.dumps(hallucination_summary, indent=2)[:4000]]
    parts += ["", JUDGE_RUBRIC]
    return "\n".join(parts)


class _RemoteChat:
    """Minimal OpenAI-compatible chat client."""
    def __init__(self, base_url: str, api_key: str, headers_extra: Optional[dict] = None):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.headers_extra = headers_extra or {}

    def chat(self, model: str, system: str, user: str, max_tokens: int = 600,
             temperature: float = 0.0, timeout: float = 60.0) -> str:
        headers = {"Authorization": f"Bearer {self.api_key}", **self.headers_extra}
        payload = {
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
        }
        with httpx.Client(timeout=timeout) as c:
            r = c.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


def _call_openrouter(model: str, system: str, user: str, key: str) -> str:
    return _RemoteChat(
        "https://openrouter.ai/api/v1", key,
        headers_extra={"HTTP-Referer": "https://github.com/interpretabile",
                       "X-Title": "interpretabile"},
    ).chat(model, system, user)


def _call_together(model: str, system: str, user: str, key: str) -> str:
    return _RemoteChat("https://api.together.xyz/v1", key).chat(model, system, user)


def _call_hf_inference(model: str, system: str, user: str, token: str) -> str:
    """HuggingFace Inference API (text-generation).  Returns raw text."""
    headers = {"Authorization": f"Bearer {token}"}
    prompt = f"<<SYS>>\n{system}\n<</SYS>>\n\n{user}\n"
    payload = {"inputs": prompt, "parameters": {"max_new_tokens": 600, "temperature": 0.0,
                                                "return_full_text": False}}
    with httpx.Client(timeout=60.0) as c:
        r = c.post(f"https://api-inference.huggingface.co/models/{model}",
                   headers=headers, json=payload)
    r.raise_for_status()
    data = r.json()
    if isinstance(data, list) and data:
        return data[0].get("generated_text", "")
    return json.dumps(data)


def _call_local(handle, system: str, user: str) -> str:
    """Run a locally-loaded judge model.  Uses the chat template if present."""
    tok = handle.tokenizer
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    if hasattr(tok, "apply_chat_template") and tok.chat_template:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    else:
        text = f"{system}\n\n{user}\n"
    enc = tok(text, return_tensors="pt").to(handle.device)
    out = handle.model.generate(**enc, max_new_tokens=600, do_sample=False,
                                pad_token_id=tok.pad_token_id or tok.eos_token_id)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)


_JSON_RE = re.compile(r"\{.*\}", re.S)


def _parse_verdict(name: str, backend: str, raw: str) -> Verdict:
    m = _JSON_RE.search(raw or "")
    if not m:
        return Verdict(name, backend, 0.5, 0.5, 0.5, 0.5, ["none"],
                       "judge returned no JSON; treating as neutral", raw=raw)
    try:
        data = json.loads(m.group(0))
    except Exception:
        return Verdict(name, backend, 0.5, 0.5, 0.5, 0.5, ["none"],
                       "judge JSON malformed; treating as neutral", raw=raw)

    def f(key, d=0.5):
        try:
            return max(0.0, min(1.0, float(data.get(key, d))))
        except Exception:
            return d
    fm = data.get("failure_modes", []) or []
    if not isinstance(fm, list):
        fm = [str(fm)]
    return Verdict(
        judge=name, backend=backend,
        factuality=f("factuality"),
        reasoning_quality=f("reasoning_quality"),
        confidence=f("confidence"),
        explanation_faithfulness=f("explanation_faithfulness"),
        failure_modes=[str(x) for x in fm][:6],
        critique=str(data.get("critique", "")).strip()[:600],
        raw=raw,
    )


# ---------------------------------------------------------------------------
# Council
# ---------------------------------------------------------------------------

class JudgeCouncil:
    def __init__(self, settings: Optional[Settings] = None):
        self.s = settings or get_settings()
        self._local_handles: dict[str, object] = {}

    def _judges(self) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        if self.s.openrouter_api_key:
            out += [("openrouter", m) for m in self.s.openrouter_judges]
        if self.s.together_api_key:
            out += [("together", m) for m in self.s.together_judges]
        if self.s.hf_api_token:
            out += [("hf", m) for m in self.s.hf_judges]
        out += [("local", m) for m in self.s.local_judges]
        return out

    def _ensure_local(self, hf_id: str):
        from .models import load_model
        if hf_id not in self._local_handles:
            self._local_handles[hf_id] = load_model(hf_id)
        return self._local_handles[hf_id]

    def deliberate(
        self,
        prompt: str,
        answer: str,
        trace_summary: dict,
        attribution_summary: Optional[dict] = None,
        hallucination_summary: Optional[dict] = None,
    ) -> CouncilVerdict:
        judges = self._judges()
        user = _build_user_message(prompt, answer, trace_summary,
                                   attribution_summary, hallucination_summary)

        if not judges:
            # No judges configured — return a self-evaluation stub from the trace itself.
            v = Verdict(
                judge="self-trace", backend="none",
                factuality=0.5, reasoning_quality=0.5, confidence=0.5,
                explanation_faithfulness=0.5,
                failure_modes=["none"],
                critique=("No external judges configured.  Set OPENROUTER_API_KEY / "
                          "TOGETHER_API_KEY / HF_API_TOKEN / LOCAL_JUDGES to populate the council."),
                raw="",
            )
            return self._aggregate([v])

        verdicts: list[Verdict] = []
        for backend, model in judges:
            try:
                if backend == "openrouter":
                    raw = _call_openrouter(model, JUDGE_SYSTEM, user, self.s.openrouter_api_key)
                elif backend == "together":
                    raw = _call_together(model, JUDGE_SYSTEM, user, self.s.together_api_key)
                elif backend == "hf":
                    raw = _call_hf_inference(model, JUDGE_SYSTEM, user, self.s.hf_api_token)
                elif backend == "local":
                    h = self._ensure_local(model)
                    raw = _call_local(h, JUDGE_SYSTEM, user)
                else:
                    continue
                verdicts.append(_parse_verdict(model, backend, raw))
            except Exception as e:
                verdicts.append(Verdict(model, backend, 0.5, 0.5, 0.5, 0.5,
                                        ["none"], f"judge call failed: {e}", raw=str(e)))

        return self._aggregate(verdicts)

    @staticmethod
    def _aggregate(verdicts: list[Verdict]) -> CouncilVerdict:
        keys = ["factuality", "reasoning_quality", "confidence", "explanation_faithfulness"]
        consensus: dict = {}
        disagreement: dict = {}
        if verdicts:
            for k in keys:
                vals = [getattr(v, k) for v in verdicts]
                mean = sum(vals) / len(vals)
                var = sum((x - mean) ** 2 for x in vals) / len(vals)
                consensus[k] = round(mean, 3)
                disagreement[k] = round(var ** 0.5, 3)

        fm: dict[str, int] = {}
        for v in verdicts:
            for m in v.failure_modes:
                if m and m != "none":
                    fm[m] = fm.get(m, 0) + 1

        # Single-number agreement: 1 - average stddev across the four scales
        agree = 1.0 - (sum(disagreement.values()) / max(1, len(disagreement))) if disagreement else 0.0
        consensus["agreement"] = round(max(0.0, min(1.0, agree)), 3)

        return CouncilVerdict(
            verdicts=verdicts,
            consensus=consensus,
            disagreement=disagreement,
            failure_modes=fm,
        )
