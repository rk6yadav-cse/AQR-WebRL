"""Variational quantum critic branch (B4, and the quantum branch of B5/P1/C2).

Pipeline per candidate row: ``projection(x) -> tanh * pi -> circuit -> readout``.
The projection, initialisation and circuit layout are VQ-WebRL 1.0's; the circuit now
runs on the batched PyTorch simulator. Noise and finite shots can be switched on for
evaluation of frozen checkpoints (``set_backend``).
"""
from __future__ import annotations

import math
from collections import defaultdict

import torch
from torch import nn

from aqr_webrl.quantum.circuits import CircuitSpec, expectation_values
from aqr_webrl.quantum.noise import NoiseModel, density_matrix_probabilities, noisy_expectations


class AngleProjection(nn.Module):
    """Linear -> LayerNorm -> GELU -> Linear -> tanh * pi (v1.0's pre-circuit encoder)."""

    def __init__(self, input_dim: int, hidden_dim: int, outputs: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, outputs),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(features)) * math.pi


class BranchBase(nn.Module):
    """Shared bookkeeping for the quantum and Fourier branches."""

    is_quantum = False

    def __init__(self):
        super().__init__()
        self.calls: dict[str, int] = defaultdict(int)
        self.last_features: torch.Tensor | None = None

    def count(self, phase: str, rows: int) -> None:
        self.calls[phase] += int(rows)

    def core_parameters(self) -> list[nn.Parameter]:
        raise NotImplementedError

    def diagnostics(self) -> dict[str, float]:
        grads = [p.grad.detach().reshape(-1).float().cpu() for p in self.core_parameters() if p.grad is not None]
        values = self.last_features
        stats = {
            "core_gradient_norm": float(torch.linalg.vector_norm(torch.cat(grads))) if grads else 0.0,
            "core_gradient_std": float(torch.cat(grads).std(unbiased=False)) if grads else 0.0,
            "mean_feature_value": 0.0,
            "std_feature_value": 0.0,
            "saturation_rate": 0.0,
        }
        if values is not None and values.numel():
            flat = values.reshape(-1).float()
            stats["mean_feature_value"] = float(flat.mean())
            stats["std_feature_value"] = float(flat.std(unbiased=False))
            stats["saturation_rate"] = float((flat.abs() > 0.95).float().mean())
        return stats


class VQQNBranch(BranchBase):
    is_quantum = True

    def __init__(
        self,
        input_dim: int,
        spec: CircuitSpec,
        *,
        projection_dim: int = 64,
        simulator_device: str = "cpu",
    ):
        super().__init__()
        self.spec = spec
        self.simulator_device = torch.device(simulator_device)
        self.projection = AngleProjection(input_dim, projection_dim, spec.qubits)
        self.q_weights = nn.Parameter(0.01 * torch.randn(spec.weight_shape))
        scales = torch.ones(spec.scale_shape)
        scales[:, :, 1] = 0.5
        self.input_scales = nn.Parameter(scales)
        self.readout = nn.Linear(spec.measurement_count, 1)
        self.noise: NoiseModel | None = None
        self.shots: int | None = None
        self._generator: torch.Generator | None = None

    def core_parameters(self) -> list[nn.Parameter]:
        return [self.q_weights, self.input_scales]

    def set_backend(self, noise: NoiseModel | None = None, shots: int | None = None, seed: int = 0) -> None:
        """Switch between ideal analytic simulation and noisy / finite-shot evaluation."""
        self.noise = None if noise is None or noise.is_ideal else noise
        self.shots = shots
        self._generator = torch.Generator(device=self.simulator_device).manual_seed(seed)

    @property
    def is_ideal(self) -> bool:
        return self.noise is None and self.shots is None

    def forward(self, features: torch.Tensor, phase: str = "train") -> torch.Tensor:
        if features.shape[0] == 0:
            return features.new_zeros(0)
        self.count(phase, features.shape[0])
        angles = self.projection(features)
        sim = self.simulator_device
        inputs = angles.to(sim)
        weights = self.q_weights.to(sim)
        scales = self.input_scales.to(sim)
        if self.is_ideal:
            expectations = expectation_values(self.spec, inputs, weights, scales)
        else:
            with torch.no_grad():
                noise = self.noise or NoiseModel()
                probabilities = density_matrix_probabilities(self.spec, inputs, weights, scales, noise)
                expectations = noisy_expectations(
                    self.spec,
                    probabilities,
                    readout_error=noise.readout_error,
                    shots=self.shots,
                    generator=self._generator,
                )
        expectations = expectations.to(features.device, features.dtype)
        self.last_features = expectations.detach()
        return self.readout(expectations).squeeze(-1)
