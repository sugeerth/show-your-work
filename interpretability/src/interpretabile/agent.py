"""Agentic orchestrator.

Not a chain — a tool-using loop.  At each step the orchestrator inspects what it has
already learned and decides what to do next:

  state.observations
       │
       ▼
   policy()   ──►   {trace, attribute, hallucinate, council, provenance, synthesize}
       │
       ▼
  next state

Routing policy (deterministic, fast, transparent):

  1. trace            (always)
  2. attribute        (always — DLA on last step)
  3. confidence_check
       if avg_top_prob >= 0.85 AND no late crystallization: skip hallucination probe
       else                                              : run hallucination probe
  4. council          (always if any judge configured)
  5. provenance       (only if a TrainingProvenance is loaded AND attribution surfaced
                       a strong neuron in a tracked parameter)
  6. synthesize       (always)

Easy to swap for an LLM-driven policy later — the contract is: a policy function takes
the running state and returns the next tool to call.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .attribution import attribution_summary
from .config import Settings, get_settings
from .hallucination import HallucinationReport, score_hallucination
from .judges import CouncilVerdict, JudgeCouncil
from .models import ModelHandle, load_model
from .provenance import TrainingProvenance, maybe_load
from .trace import Trace, Tracer, summarize_trace


@dataclass
class AnalysisResult:
    prompt: str
    answer: str
    trace_summary: dict
    attribution: dict
    hallucination: Optional[dict]
    council: Optional[dict]
    provenance: Optional[dict]
    synthesis: str
    decisions: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "prompt": self.prompt,
            "answer": self.answer,
            "trace": self.trace_summary,
            "attribution": self.attribution,
            "hallucination": self.hallucination,
            "council": self.council,
            "provenance": self.provenance,
            "synthesis": self.synthesis,
            "agent_decisions": self.decisions,
        }


class Orchestrator:
    """Stateful, reusable analysis pipeline.  One orchestrator per loaded model."""

    def __init__(
        self,
        handle: Optional[ModelHandle] = None,
        settings: Optional[Settings] = None,
        provenance: Optional[TrainingProvenance] = None,
    ):
        self.s = settings or get_settings()
        self.handle = handle or load_model()
        self.tracer = Tracer(self.handle)
        self.council = JudgeCouncil(self.s)
        self.provenance = provenance or maybe_load(self.s.provenance_path)

    # ------------- main entry point -------------------------------------------

    def analyze(
        self,
        prompt: str,
        *,
        max_new_tokens: Optional[int] = None,
        run_hallucination: Optional[bool] = None,
        run_council: bool = True,
        semantic_n_samples: int = 4,
    ) -> AnalysisResult:
        decisions: list[str] = []
        n = max_new_tokens or self.s.max_new_tokens

        decisions.append(f"trace: greedy generation, max_new_tokens={n}")
        trace = self.tracer.run(prompt, max_new_tokens=n, temperature=0.0)
        trace_summary = summarize_trace(trace)

        decisions.append("attribute: DLA on final generated token")
        attr = attribution_summary(self.handle, trace, step_idx=-1, k=8)

        # ----- adaptive hallucination probe -----
        hallucination_dict: Optional[dict] = None
        if run_hallucination is None:
            avg_top = sum(s.top_probs[0] for s in trace.steps if s.top_probs) / max(1, len(trace.steps))
            late = any(
                (a.get("crystallized_at_layer") is None or
                 (a.get("crystallized_at_layer") is not None and
                  a["crystallized_at_layer"] >= 0.85 * trace.num_layers))
                for a in [attr]
            )
            run_hallucination = avg_top < 0.85 or late
            decisions.append(
                f"halluc: avg_top_prob={avg_top:.2f} late={late} -> {'run' if run_hallucination else 'skip'}"
            )
        if run_hallucination:
            report = score_hallucination(
                self.handle, trace, semantic_n_samples=semantic_n_samples,
            )
            hallucination_dict = report.as_dict()

        # ----- council -----
        council_dict: Optional[dict] = None
        if run_council:
            decisions.append("council: deliberate")
            verdict = self.council.deliberate(
                prompt=prompt,
                answer=trace.completion,
                trace_summary=trace_summary,
                attribution_summary=attr,
                hallucination_summary=hallucination_dict,
            )
            council_dict = verdict.as_dict()
        else:
            decisions.append("council: skipped by caller")

        # ----- provenance bridge -----
        prov_dict: Optional[dict] = None
        if self.provenance is not None and attr.get("top_mlp_neurons"):
            decisions.append("provenance: bridging attribution → training events")
            bridged = []
            for n_attr in attr["top_mlp_neurons"][:5]:
                # Try the most common parameter naming conventions for MLP down-projection.
                for pname in (
                    f"model.layers.{n_attr['layer']}.mlp.down_proj.weight",
                    f"transformer.h.{n_attr['layer']}.mlp.c_proj.weight",
                    f"gpt_neox.layers.{n_attr['layer']}.mlp.dense_4h_to_h.weight",
                ):
                    explanation = self.provenance.explain_neuron(pname, n_attr["neuron"])
                    if explanation["n_events"] > 0:
                        bridged.append({"neuron": n_attr, "training_events": explanation})
                        break
            prov_dict = {
                "summary": self.provenance.summary(),
                "bridged_neurons": bridged,
            }

        synthesis = self._synthesize(
            prompt, trace, attr, hallucination_dict, council_dict, prov_dict
        )

        return AnalysisResult(
            prompt=prompt,
            answer=trace.completion,
            trace_summary=trace_summary,
            attribution=attr,
            hallucination=hallucination_dict,
            council=council_dict,
            provenance=prov_dict,
            synthesis=synthesis,
            decisions=decisions,
        )

    # ------------- synthesis --------------------------------------------------

    @staticmethod
    def _synthesize(
        prompt: str,
        trace: Trace,
        attr: dict,
        hallucination: Optional[dict],
        council: Optional[dict],
        provenance: Optional[dict],
    ) -> str:
        """Produce the human-readable, multi-layer explanation."""
        lines: list[str] = []
        lines.append(f"FINAL ANSWER: {trace.completion.strip() or '(empty)'}")
        lines.append("")
        lines.append("CAUSAL TRACE")
        crys = attr.get("crystallized_at_layer")
        n_layers = trace.num_layers
        if crys is None:
            lines.append(f"  - chosen token did not become top-1 in lens until the final layer")
        else:
            frac = crys / max(1, n_layers)
            lines.append(f"  - chosen token first dominated lens at layer {crys}/{n_layers} ({frac:.0%} depth)")
        if attr.get("top_mlp_neurons"):
            n0 = attr["top_mlp_neurons"][0]
            lines.append(
                f"  - largest MLP neuron contribution: layer {n0['layer']} neuron {n0['neuron']} "
                f"(act={n0['act']}, contrib={n0['contrib']})"
            )
        if attr.get("top_heads"):
            h0 = attr["top_heads"][0]
            lines.append(
                f"  - most concentrated attention head: layer {h0['layer']} head {h0['head']} "
                f"(concentration={h0['concentration']})"
            )

        if hallucination:
            lines.append("")
            lines.append(f"HALLUCINATION RISK: {hallucination['risk'].upper()} "
                         f"(composite={hallucination['composite_score']})")
            for note in hallucination.get("notes", []):
                lines.append(f"  - {note}")

        if council:
            lines.append("")
            cons = council.get("consensus", {})
            if cons:
                lines.append(
                    f"COUNCIL: factuality={cons.get('factuality')}, "
                    f"reasoning={cons.get('reasoning_quality')}, "
                    f"explanation_faithfulness={cons.get('explanation_faithfulness')}, "
                    f"agreement={cons.get('agreement')}"
                )
            fm = council.get("failure_modes") or {}
            if fm:
                top_fm = sorted(fm.items(), key=lambda x: -x[1])[:3]
                lines.append("  - flagged failure modes: " + ", ".join(f"{k}×{v}" for k, v in top_fm))

        if provenance and provenance.get("bridged_neurons"):
            lines.append("")
            lines.append("TRAINING PROVENANCE (self-trained model only)")
            for b in provenance["bridged_neurons"][:3]:
                ev = b["training_events"]["events"][:1]
                if ev:
                    e = ev[0]
                    lines.append(
                        f"  - neuron L{b['neuron']['layer']}/{b['neuron']['neuron']} ← "
                        f"largest update at step {e['step']} on GPU {e['gpu_rank']} "
                        f"(loss={e['loss']:.3f}, batch_hash={e['batch_hash'][:10]})"
                    )

        lines.append("")
        lines.append("LIMITATIONS")
        lines.append("  - Direct logit attribution is a linear approximation; layer-norm and downstream")
        lines.append("    composition can change the picture.  Use activation patching for causal claims.")
        lines.append("  - Hallucination scores are correlational signals, not proofs.")
        if not provenance:
            lines.append("  - Training provenance is approximate even when present, and absent for public")
            lines.append("    open-weight models — set INTERPRETABILE_PROVENANCE_PATH for self-trained models.")

        return "\n".join(lines)
