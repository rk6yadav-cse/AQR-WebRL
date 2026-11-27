"""Variational circuit specification and a batched PyTorch statevector simulator.

The circuit is the VQ-WebRL 1.0 layout, generalised for the circuit ablation study:

    for layer in range(L):
        for wire in range(q):
            if re-uploading or layer == 0:
                RY(s[l, w, 0] * x_w); RZ(s[l, w, 1] * x_w)      # trainable input scales
            RX(theta[l, w, 0]); RY(theta[l, w, 1]); RZ(theta[l, w, 2])
        CNOT over the entangling pairs (none / linear chain / ring)
    measure <Z_w> (and <Z_w Z_{w+1}> for the "z_zz" readout)

v1.0 evaluated one PennyLane QNode per candidate row, which cost about 6 ms per call
and made VQQN 8-10x slower than GNN-DQN. Here the whole batch of rows is one tensor
program: the state of B circuits is a (B, 2**q) complex tensor, so a training update
over a few hundred candidate rows costs about as much as a small MLP layer. Wire 0 is
the most significant bit, matching PennyLane's convention, and
``tests/aqr/test_quantum_sim.py`` checks expectations and gradients against PennyLane.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

import torch


class GateOp(NamedTuple):
    name: str  # RX | RY | RZ | CNOT
    wires: tuple[int, ...]
    source: str  # "input" | "weight" | "none"
    index: tuple[int, int, int] | None  # (layer, wire, slot) into scales / weights


@dataclass(frozen=True)
class CircuitSpec:
    qubits: int = 4
    layers: int = 2
    encoding: str = "reupload"  # angle | reupload
    entanglement: str = "ring"  # none | linear | ring
    observables: str = "z_zz"  # z | z_zz

    def __post_init__(self) -> None:
        if self.qubits < 1 or self.layers < 1:
            raise ValueError("qubits and layers must be positive")
        if self.encoding not in {"angle", "reupload"}:
            raise ValueError(f"Unknown encoding '{self.encoding}'")
        if self.entanglement not in {"none", "linear", "ring"}:
            raise ValueError(f"Unknown entanglement '{self.entanglement}'")
        if self.observables not in {"z", "z_zz"}:
            raise ValueError(f"Unknown observables '{self.observables}'")

    @property
    def encoding_layers(self) -> int:
        return self.layers if self.encoding == "reupload" else 1

    @property
    def weight_shape(self) -> tuple[int, int, int]:
        return (self.layers, self.qubits, 3)

    @property
    def scale_shape(self) -> tuple[int, int, int]:
        return (self.encoding_layers, self.qubits, 2)

    @property
    def trainable_parameters(self) -> int:
        return self.layers * self.qubits * 3 + self.encoding_layers * self.qubits * 2

    def entangling_pairs(self) -> list[tuple[int, int]]:
        q = self.qubits
        if self.entanglement == "none" or q < 2:
            return []
        if self.entanglement == "linear":
            return [(wire, wire + 1) for wire in range(q - 1)]
        return [(wire, (wire + 1) % q) for wire in range(q)]

    def observable_wires(self) -> list[tuple[int, ...]]:
        q = self.qubits
        wires: list[tuple[int, ...]] = [(wire,) for wire in range(q)]
        if self.observables == "z_zz" and q >= 2:
            pairs = [(0, 1)] if q == 2 else [(wire, (wire + 1) % q) for wire in range(q)]
            wires.extend(pairs)
        return wires

    @property
    def measurement_count(self) -> int:
        return len(self.observable_wires())

    def operations(self) -> list[GateOp]:
        ops: list[GateOp] = []
        for layer in range(self.layers):
            for wire in range(self.qubits):
                if self.encoding == "reupload" or layer == 0:
                    enc_layer = layer if self.encoding == "reupload" else 0
                    ops.append(GateOp("RY", (wire,), "input", (enc_layer, wire, 0)))
                    ops.append(GateOp("RZ", (wire,), "input", (enc_layer, wire, 1)))
                ops.append(GateOp("RX", (wire,), "weight", (layer, wire, 0)))
                ops.append(GateOp("RY", (wire,), "weight", (layer, wire, 1)))
                ops.append(GateOp("RZ", (wire,), "weight", (layer, wire, 2)))
            for control, target in self.entangling_pairs():
                ops.append(GateOp("CNOT", (control, target), "none", None))
        return ops

    def resources(self) -> dict[str, int]:
        ops = self.operations()
        clock = [0] * self.qubits
        for op in ops:
            if len(op.wires) == 1:
                clock[op.wires[0]] += 1
            else:
                start = max(clock[wire] for wire in op.wires) + 1
                for wire in op.wires:
                    clock[wire] = start
        return {
            "qubits": self.qubits,
            "circuit_layers": self.layers,
            "rotation_gate_count": sum(1 for op in ops if op.name != "CNOT"),
            "cnot_gate_count": sum(1 for op in ops if op.name == "CNOT"),
            "circuit_depth": max(clock) if clock else 0,
            "measurement_count": self.measurement_count,
            "circuit_parameters": self.trainable_parameters,
        }

    def label(self) -> str:
        return (
            f"{self.qubits}q-L{self.layers}-{self.encoding}-{self.entanglement}-{self.observables}"
        )


def rotation_matrices(name: str, angles: torch.Tensor) -> torch.Tensor:
    """Batched single-qubit rotation matrices, shape (B, 2, 2), complex."""
    half = angles / 2
    cos = torch.cos(half)
    sin = torch.sin(half)
    zero = torch.zeros_like(cos)
    if name == "RX":
        real = torch.stack([torch.stack([cos, zero], -1), torch.stack([zero, cos], -1)], -2)
        imag = torch.stack([torch.stack([zero, -sin], -1), torch.stack([-sin, zero], -1)], -2)
    elif name == "RY":
        real = torch.stack([torch.stack([cos, -sin], -1), torch.stack([sin, cos], -1)], -2)
        imag = torch.zeros_like(real)
    elif name == "RZ":
        real = torch.stack([torch.stack([cos, zero], -1), torch.stack([zero, cos], -1)], -2)
        imag = torch.stack([torch.stack([-sin, zero], -1), torch.stack([zero, sin], -1)], -2)
    else:
        raise ValueError(f"Unknown rotation {name}")
    return torch.complex(real, imag)


def gate_angles(
    op: GateOp,
    inputs: torch.Tensor,
    weights: torch.Tensor,
    scales: torch.Tensor,
) -> torch.Tensor:
    """Per-row rotation angle for one gate, shape (B,)."""
    layer, wire, slot = op.index  # type: ignore[misc]
    if op.source == "input":
        return scales[layer, wire, slot] * inputs[:, wire]
    return weights[layer, wire, slot].expand(inputs.shape[0])


@lru_cache(maxsize=64)
def _cnot_permutation(qubits: int, control: int, target: int) -> tuple[int, ...]:
    dim = 1 << qubits
    cbit = 1 << (qubits - 1 - control)
    tbit = 1 << (qubits - 1 - target)
    return tuple(index ^ tbit if index & cbit else index for index in range(dim))


def cnot_permutation(qubits: int, control: int, target: int, device) -> torch.Tensor:
    return torch.tensor(_cnot_permutation(qubits, control, target), device=device)


@lru_cache(maxsize=64)
def _observable_table(qubits: int, observable_wires: tuple[tuple[int, ...], ...]) -> tuple:
    dim = 1 << qubits
    rows = []
    for index in range(dim):
        signs = [1 - 2 * ((index >> (qubits - 1 - wire)) & 1) for wire in range(qubits)]
        row = []
        for wires in observable_wires:
            value = 1
            for wire in wires:
                value *= signs[wire]
            row.append(value)
        rows.append(tuple(row))
    return tuple(rows)


def observable_matrix(spec: CircuitSpec, device, dtype=torch.float32) -> torch.Tensor:
    """(2**q, m) matrix of +-1 eigenvalues; expectations = probabilities @ matrix."""
    table = _observable_table(spec.qubits, tuple(spec.observable_wires()))
    return torch.tensor(table, device=device, dtype=dtype)


def apply_single_qubit(state: torch.Tensor, matrices: torch.Tensor, wire: int, qubits: int) -> torch.Tensor:
    batch = state.shape[0]
    left = 1 << wire
    right = 1 << (qubits - 1 - wire)
    reshaped = state.reshape(batch, left, 2, right)
    updated = torch.einsum("bij,bajc->baic", matrices, reshaped)
    return updated.reshape(batch, 1 << qubits)


def statevector_probabilities(
    spec: CircuitSpec,
    inputs: torch.Tensor,
    weights: torch.Tensor,
    scales: torch.Tensor,
) -> torch.Tensor:
    """Run the circuit on B input rows; returns basis-state probabilities (B, 2**q)."""
    batch = inputs.shape[0]
    dim = 1 << spec.qubits
    real = torch.zeros(batch, dim, device=inputs.device, dtype=inputs.dtype)
    real[:, 0] = 1.0
    state = torch.complex(real, torch.zeros_like(real))
    for op in spec.operations():
        if op.name == "CNOT":
            perm = cnot_permutation(spec.qubits, op.wires[0], op.wires[1], inputs.device)
            state = state[:, perm]
            continue
        angles = gate_angles(op, inputs, weights, scales)
        state = apply_single_qubit(
            state, rotation_matrices(op.name, angles), op.wires[0], spec.qubits
        )
    return state.real.square() + state.imag.square()


def expectation_values(
    spec: CircuitSpec,
    inputs: torch.Tensor,
    weights: torch.Tensor,
    scales: torch.Tensor,
) -> torch.Tensor:
    """Exact (analytic, noiseless) expectations, shape (B, measurement_count)."""
    probabilities = statevector_probabilities(spec, inputs, weights, scales)
    return probabilities @ observable_matrix(spec, inputs.device, probabilities.dtype)
