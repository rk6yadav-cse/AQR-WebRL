"""B3: classical Fourier-feature critic, the tightest classical control for the VQQN.

A data re-uploading circuit with angle encoding computes a truncated Fourier series of
its encoded inputs (Schuld, Sweke & Meyer, Phys. Rev. A 103, 032430, 2021). This head
keeps everything around the circuit identical to the VQQN branch -- the same
``AngleProjection`` to q angles, the same readout -- and replaces the circuit with K
learnable Fourier features

    f_k(x) = cos(omega_k . x + phi_k),   omega_k in R^q, phi_k in R.

With K chosen so that K (q + 1) equals the circuit's trainable parameter count, the
two branches have the same number of "core" parameters; for the default 4-qubit,
2-layer circuit this is exact (8 x 5 = 40) and K equals the 8 measured observables, so
even the readout layers are the same size. If B3 matches VQQN, the observed gains are
explained by the Fourier inductive bias rather than by quantum computation.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from aqr_webrl.models.vqqn_critic import AngleProjection, BranchBase
from aqr_webrl.quantum.circuits import CircuitSpec


def fourier_feature_count(spec: CircuitSpec, override: int | None = None) -> int:
    if override:
        return int(override)
    return max(1, round(spec.trainable_parameters / (spec.qubits + 1)))


class FourierBranch(BranchBase):
    def __init__(self, input_dim: int, spec: CircuitSpec, *, features: int, projection_dim: int = 64):
        super().__init__()
        self.spec = spec
        self.projection = AngleProjection(input_dim, projection_dim, spec.qubits)
        self.omega = nn.Parameter(torch.empty(features, spec.qubits).uniform_(-1.0, 1.0))
        self.phi = nn.Parameter(torch.empty(features).uniform_(-math.pi, math.pi))
        self.readout = nn.Linear(features, 1)

    def core_parameters(self) -> list[nn.Parameter]:
        return [self.omega, self.phi]

    def forward(self, features: torch.Tensor, phase: str = "train") -> torch.Tensor:
        if features.shape[0] == 0:
            return features.new_zeros(0)
        self.count(phase, features.shape[0])
        angles = self.projection(features)
        fourier = torch.cos(angles @ self.omega.t() + self.phi)
        self.last_features = fourier.detach()
        return self.readout(fourier).squeeze(-1)
