"""Training-time provenance: the only honest way to map a weight back to *which training
events shaped it most*.

The Kaggle notebook in `notebooks/kaggle_train_provenance.ipynb` writes one JSON line per
training step:

  {
    "step": int, "gpu_rank": int, "epoch": int,
    "batch_indices": [global_dataset_index, ...],
    "batch_hash": "sha256-of-batch-contents",
    "loss": float,
    "lr": float,
    "param_grad_norms": {param_name: float, ...},
    "param_top_changed": {param_name: [(neuron_or_row_idx, |Δ|), ...top-K], ...}
  }

`TrainingProvenance` indexes those events so you can ask:

  * Which training steps most-strongly updated MLP layer 7 neuron 153?
    → `prov.events_for(param="model.layers.7.mlp.down_proj.weight", row=153)`
  * Which dataset indices appear in those batches?
    → join the events with the dataset

This works ONLY for models you trained yourself (or with an open training log).  For
public open-weights, training provenance does not exist; use this for the locally trained
model emitted by the Kaggle notebook.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional


@dataclass
class TrainingEvent:
    step: int
    gpu_rank: int
    epoch: int
    loss: float
    lr: float
    batch_indices: list[int]
    batch_hash: str
    param_grad_norms: dict[str, float]
    param_top_changed: dict[str, list[tuple[int, float]]]


@dataclass
class TrainingProvenance:
    events: list[TrainingEvent] = field(default_factory=list)
    # index: (param_name, row_idx) -> list of step indices into self.events
    _row_index: dict[tuple[str, int], list[int]] = field(default_factory=dict)
    # index: param_name -> list of step indices, sorted by grad-norm desc
    _param_index: dict[str, list[int]] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> "TrainingProvenance":
        p = Path(path)
        events: list[TrainingEvent] = []
        with p.open("r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                events.append(TrainingEvent(
                    step=int(d.get("step", 0)),
                    gpu_rank=int(d.get("gpu_rank", 0)),
                    epoch=int(d.get("epoch", 0)),
                    loss=float(d.get("loss", 0.0)),
                    lr=float(d.get("lr", 0.0)),
                    batch_indices=list(d.get("batch_indices", [])),
                    batch_hash=str(d.get("batch_hash", "")),
                    param_grad_norms=dict(d.get("param_grad_norms", {})),
                    param_top_changed={
                        k: [(int(r), float(m)) for r, m in v]
                        for k, v in d.get("param_top_changed", {}).items()
                    },
                ))
        prov = cls(events=events)
        prov._build_indexes()
        return prov

    def _build_indexes(self):
        self._row_index = defaultdict(list)
        self._param_index = {}
        for i, ev in enumerate(self.events):
            for pname, rows in ev.param_top_changed.items():
                for row, _mag in rows:
                    self._row_index[(pname, row)].append(i)
            for pname in ev.param_grad_norms:
                self._param_index.setdefault(pname, []).append(i)
        for pname, idxs in self._param_index.items():
            idxs.sort(key=lambda i: self.events[i].param_grad_norms.get(pname, 0.0), reverse=True)

    # ---- queries -------------------------------------------------------------

    def events_for_param(self, param: str, top: int = 10) -> list[TrainingEvent]:
        """Top training events by gradient norm on a given parameter tensor."""
        return [self.events[i] for i in self._param_index.get(param, [])[:top]]

    def events_for_neuron(self, param: str, row: int) -> list[TrainingEvent]:
        """Training events where the given row (≈ neuron) of `param` was among the most
        strongly updated weights."""
        return [self.events[i] for i in self._row_index.get((param, row), [])]

    def explain_neuron(self, param: str, row: int, top: int = 5) -> dict:
        evs = self.events_for_neuron(param, row)[:top]
        return {
            "param": param,
            "row": row,
            "n_events": len(evs),
            "events": [
                {
                    "step": e.step, "gpu_rank": e.gpu_rank, "epoch": e.epoch,
                    "loss": e.loss, "lr": e.lr,
                    "batch_hash": e.batch_hash,
                    "batch_indices_sample": e.batch_indices[:8],
                    "magnitude": dict(e.param_top_changed.get(param, [])).get(row, None),
                }
                for e in evs
            ],
            "caveats": [
                "Top-changed-weights is a sketch, not a complete update history.",
                "Influence on the final weight is path-dependent: large updates that were "
                "later overwritten do not necessarily explain final behavior.",
                "GPU rank reflects shard assignment, not semantic specialization.",
            ],
        }

    def summary(self) -> dict:
        if not self.events:
            return {"n_events": 0}
        steps = [e.step for e in self.events]
        gpus = sorted({e.gpu_rank for e in self.events})
        params_seen = sorted({p for e in self.events for p in e.param_grad_norms})
        return {
            "n_events": len(self.events),
            "step_range": [min(steps), max(steps)],
            "gpus": gpus,
            "n_params_tracked": len(params_seen),
            "params_sample": params_seen[:8],
        }


def maybe_load(path: Optional[str]) -> Optional[TrainingProvenance]:
    if not path:
        return None
    if not Path(path).exists():
        return None
    return TrainingProvenance.load(path)
