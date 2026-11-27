"""Q-networks over batched candidate actions.

All networks share the interface ``forward(batch, rows=None, phase=...)``:

- ``rows`` selects which flattened candidate rows need a Q-value (the TD update needs
  only the chosen action of each state, so expensive branches are evaluated on those
  rows only); ``None`` means every candidate.
- ``phase`` is one of ``train`` (TD prediction), ``target`` (bootstrap targets),
  ``act`` (behaviour policy during training) and ``eval`` (frozen evaluation). The
  adaptive gate is soft in every phase except ``eval``, where it is a hard decision
  that skips the branch for closed rows.

Branch evaluations are counted per phase, which gives exact circuit-call accounting.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn

from aqr_webrl.config import GateConfig
from aqr_webrl.env.encoding import GraphBatch
from aqr_webrl.models.adaptive_gate import AdaptiveGate
from aqr_webrl.models.gnn_encoder import StateActionEncoder
from aqr_webrl.models.segments import segment_max, segment_rank
from aqr_webrl.models.vqqn_critic import BranchBase


@dataclass
class CriticOutput:
    q: torch.Tensor
    gate_all: torch.Tensor | None = None  # soft gate for every candidate (learned gate only)
    stats: dict[str, float] = field(default_factory=dict)


def _rows(batch: GraphBatch, rows: torch.Tensor | None, device) -> torch.Tensor:
    if rows is None:
        return torch.arange(batch.num_actions, device=device)
    return rows


class QNetwork(nn.Module):
    family = "classical"

    def __init__(self, encoder: StateActionEncoder):
        super().__init__()
        self.encoder = encoder

    @property
    def branch(self) -> BranchBase | None:
        return getattr(self, "_branch", None)


class ClassicalQNetwork(QNetwork):
    """MLP-DQN, GNN-DQN (B1) and parameter-matched GNN-DQN (B2)."""

    def __init__(self, encoder: StateActionEncoder, head: nn.Module):
        super().__init__(encoder)
        self.head = head

    def forward(self, batch: GraphBatch, rows=None, phase: str = "train") -> CriticOutput:
        features = self.encoder(batch)
        if rows is not None:
            features = features[rows]
        return CriticOutput(self.head(features))


class BranchQNetwork(QNetwork):
    """Fourier critic (B3) and pure VQQN (B4): Q = branch(x)."""

    family = "branch"

    def __init__(self, encoder: StateActionEncoder, branch: BranchBase):
        super().__init__(encoder)
        self._branch = branch

    def forward(self, batch: GraphBatch, rows=None, phase: str = "train") -> CriticOutput:
        features = self.encoder(batch)
        if rows is not None:
            features = features[rows]
        return CriticOutput(self._branch(features, phase))


class ResidualQNetwork(QNetwork):
    """Residual VQQN (B5) and residual Fourier: Q = Q_C + alpha * branch(x)."""

    family = "residual"

    def __init__(self, encoder: StateActionEncoder, head: nn.Module, branch: BranchBase, scale_init: float):
        super().__init__(encoder)
        self.head = head
        self._branch = branch
        self.residual_scale = nn.Parameter(torch.tensor(float(scale_init)))

    def forward(self, batch: GraphBatch, rows=None, phase: str = "train") -> CriticOutput:
        features = self.encoder(batch)
        if rows is not None:
            features = features[rows]
        q = self.head(features) + self.residual_scale * self._branch(features, phase)
        return CriticOutput(q, stats={"residual_scale": float(self.residual_scale.detach())})


class AdaptiveResidualQNetwork(QNetwork):
    """Q_AQR(s, a) = Q_C(s, a) + g(s, a) * Q_branch(s, a).

    - P1 (``aqr_dqn``): learned gate, quantum branch.
    - C1 (``aqr_classical_dqn``): learned gate, Fourier branch (gate without quantum).
    - C2 (``aqr_random_gate_dqn``): random Bernoulli gate, quantum branch.
    - ``aqr_shortlist_dqn``: P1 restricted to the classical top-K candidates.
    """

    family = "adaptive"

    def __init__(
        self,
        encoder: StateActionEncoder,
        head: nn.Module,
        branch: BranchBase,
        gate_config: GateConfig,
        gate_mode: str,
    ):
        super().__init__(encoder)
        if gate_mode not in {"learned", "random", "always"}:
            raise ValueError(f"Unknown gate mode '{gate_mode}'")
        self.head = head
        self._branch = branch
        self.gate_config = gate_config
        self.gate_mode = gate_mode
        self.gate = AdaptiveGate(encoder.output_dim, gate_config) if gate_mode == "learned" else None
        self.gate_warmup = gate_mode == "learned" and gate_config.warmup_updates > 0
        self.eval_threshold = float(gate_config.threshold)

    @torch.no_grad()
    def gate_values(self, batch: GraphBatch) -> torch.Tensor:
        """Soft gate for every candidate without evaluating the branch (calibration)."""
        features = self.encoder(batch)
        classical = self.head(features)
        margin = classical - segment_max(classical, batch)[batch.action_graph]
        return self.gate(features, classical, margin)

    def forward(self, batch: GraphBatch, rows=None, phase: str = "train") -> CriticOutput:
        features = self.encoder(batch)
        classical_all = self.head(features)
        selected = _rows(batch, rows, features.device)
        gate_all = None
        if self.gate_mode == "learned":
            margin = classical_all - segment_max(classical_all, batch)[batch.action_graph]
            gate_all = self.gate(features, classical_all, margin)
            gate = torch.ones_like(gate_all[selected]) if self.gate_warmup else gate_all[selected]
            if phase == "eval" and not self.gate_warmup:
                open_rows = gate > self.eval_threshold
            else:
                open_rows = torch.ones_like(gate, dtype=torch.bool)
        elif self.gate_mode == "random":
            open_rows = torch.rand(selected.shape[0], device=features.device) < self.gate_config.random_rate
            gate = open_rows.to(features.dtype)
        else:
            gate = torch.ones(selected.shape[0], device=features.device, dtype=features.dtype)
            open_rows = torch.ones_like(gate, dtype=torch.bool)
        if self.gate_config.shortlist_k > 0:
            shortlisted = segment_rank(classical_all.detach(), batch)[selected] < self.gate_config.shortlist_k
            open_rows = open_rows & shortlisted
        open_index = open_rows.nonzero(as_tuple=False).squeeze(1)
        q = classical_all[selected]
        if open_index.numel():
            branch_q = self._branch(features[selected][open_index], phase)
            contribution = torch.zeros_like(q).index_add(0, open_index, gate[open_index] * branch_q)
            q = q + contribution
        stats = {
            "gate_mean": float(gate_all.detach().mean()) if gate_all is not None else float(gate.detach().float().mean()),
            "open_fraction": float(open_rows.float().mean()) if open_rows.numel() else 0.0,
            "branch_rows": float(open_index.numel()),
        }
        return CriticOutput(q, gate_all=gate_all, stats=stats)
