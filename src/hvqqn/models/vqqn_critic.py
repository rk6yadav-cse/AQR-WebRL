from __future__ import annotations

import math
import time

import pennylane as qml
import torch
from torch import nn


class VQQNHead(nn.Module):
    """Action-conditioned variational quantum critic head."""

    def __init__(
        self,
        *,
        input_dim: int,
        qubits: int = 4,
        layers: int = 2,
        shots: int | None = None,
        noise: float = 0.0,
        entanglement: bool = True,
        data_reuploading: bool = True,
    ):
        super().__init__()
        self.qubits = qubits
        self.layers = layers
        self.noise = noise
        self.entanglement = entanglement
        self.data_reuploading = data_reuploading
        self.projection = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, qubits),
        )
        self.q_weights = nn.Parameter(0.01 * torch.randn(layers, qubits, 3))
        input_scales = torch.ones(layers, qubits, 2)
        input_scales[:, :, 1] = 0.5
        self.input_scales = nn.Parameter(input_scales)
        self.readout = nn.Linear(qubits * 2, 1)
        self.circuit_calls = 0
        self.quantum_forward_time_ms = 0.0
        self.last_expectations: torch.Tensor | None = None
        self._last_snapshot_calls = 0
        self._last_snapshot_forward_time_ms = 0.0
        device_name, diff_method = _select_quantum_backend(noise=noise, shots=shots)
        self.shots = shots
        self.device_name = device_name
        self.diff_method = diff_method
        self.dev = qml.device(device_name, wires=qubits, shots=shots)
        self.circuit = qml.QNode(
            self._circuit,
            self.dev,
            interface="torch",
            diff_method=self.diff_method,
        )

    def _apply(self, fn):
        # PennyLane default simulators are CPU-oriented. Keep this head on CPU even
        # when the enclosing VQQN model moves its classical encoder to CUDA.
        return self

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        projected = torch.tanh(self.projection(features)) * math.pi
        outputs = []
        expectations = []
        started = time.perf_counter()
        for row in projected:
            measurements = self.circuit(row, self.q_weights, self.input_scales)
            if isinstance(measurements, (list, tuple)):
                measurements = torch.stack(list(measurements))
            measurements = measurements.to(features.dtype)
            expectations.append(measurements.detach().cpu())
            outputs.append(self.readout(measurements).squeeze(-1))
        self.circuit_calls += int(projected.shape[0])
        self.quantum_forward_time_ms += (time.perf_counter() - started) * 1000.0
        if expectations:
            self.last_expectations = torch.stack(expectations)
        return torch.stack(outputs)

    def quantum_metric_snapshot(self) -> dict[str, float | int | None]:
        if self.last_expectations is None or self.last_expectations.numel() == 0:
            mean_exp = 0.0
            std_exp = 0.0
            saturation = 0.0
        else:
            values = self.last_expectations.reshape(-1).float()
            mean_exp = float(values.mean().item())
            std_exp = float(values.std(unbiased=False).item())
            saturation = float((values.abs() > 0.95).float().mean().item())
        grads = []
        if self.q_weights.grad is not None:
            grads.append(self.q_weights.grad.detach().reshape(-1).float().cpu())
        if self.input_scales.grad is not None:
            grads.append(self.input_scales.grad.detach().reshape(-1).float().cpu())
        if grads:
            grad_values = torch.cat(grads)
            mean_grad = float(torch.linalg.vector_norm(grad_values, ord=2).item())
            std_grad = float(grad_values.std(unbiased=False).item())
        else:
            mean_grad = 0.0
            std_grad = 0.0
        calls_since_last = self.circuit_calls - self._last_snapshot_calls
        forward_time_since_last = (
            self.quantum_forward_time_ms - self._last_snapshot_forward_time_ms
        )
        self._last_snapshot_calls = self.circuit_calls
        self._last_snapshot_forward_time_ms = self.quantum_forward_time_ms
        encoding_layers = self.layers if self.data_reuploading else 1
        rotation_gate_count = (
            self.layers * self.qubits * 3 + encoding_layers * self.qubits * 2
        )
        circuit_depth = (
            self.layers * 3
            + encoding_layers * 2
            + (self.layers * self.qubits if self.entanglement else 0)
        )
        return {
            "qubits": self.qubits,
            "circuit_layers": self.layers,
            "circuit_depth": circuit_depth,
            "rotation_gate_count": rotation_gate_count,
            "cnot_gate_count": self.layers * self.qubits if self.entanglement else 0,
            "measurement_count": self.qubits * 2,
            "shot_count": self.shots,
            "quantum_device": self.device_name,
            "diff_method": self.diff_method,
            "entanglement": self.entanglement,
            "data_reuploading": self.data_reuploading,
            "mean_quantum_gradient_norm": mean_grad,
            "std_quantum_gradient_norm": std_grad,
            "mean_expectation_value": mean_exp,
            "std_expectation_value": std_exp,
            "saturation_rate": saturation,
            "circuit_calls": self.circuit_calls,
            "circuit_calls_since_last": calls_since_last,
            "quantum_forward_time_ms": forward_time_since_last,
            "mean_quantum_forward_time_ms_per_call": (
                forward_time_since_last / calls_since_last
                if calls_since_last > 0
                else 0.0
            ),
        }

    def _circuit(self, inputs, weights, input_scales):
        for layer in range(self.layers):
            for wire in range(self.qubits):
                if self.data_reuploading or layer == 0:
                    qml.RY(input_scales[layer, wire, 0] * inputs[wire], wires=wire)
                    qml.RZ(input_scales[layer, wire, 1] * inputs[wire], wires=wire)
                qml.RX(weights[layer, wire, 0], wires=wire)
                qml.RY(weights[layer, wire, 1], wires=wire)
                qml.RZ(weights[layer, wire, 2], wires=wire)
                if self.noise > 0:
                    qml.DepolarizingChannel(self.noise, wires=wire)
            if self.entanglement:
                for wire in range(self.qubits):
                    qml.CNOT(wires=[wire, (wire + 1) % self.qubits])
        measurements = [qml.expval(qml.PauliZ(wire)) for wire in range(self.qubits)]
        measurements.extend(
            qml.expval(qml.PauliZ(wire) @ qml.PauliZ((wire + 1) % self.qubits))
            for wire in range(self.qubits)
        )
        return measurements


def _select_quantum_backend(*, noise: float, shots: int | None) -> tuple[str, str]:
    if noise > 0:
        return "default.mixed", "parameter-shift"
    if shots is not None:
        return "lightning.qubit" if _device_available("lightning.qubit") else "default.qubit", "parameter-shift"
    if _device_available("lightning.qubit"):
        return "lightning.qubit", "adjoint"
    return "default.qubit", "backprop"


def _device_available(name: str) -> bool:
    try:
        qml.device(name, wires=1)
    except Exception:
        return False
    return True
