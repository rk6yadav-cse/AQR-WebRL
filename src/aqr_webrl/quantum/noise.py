"""Noisy evaluation of frozen circuits with a batched density-matrix simulator.

Noise follows the Qiskit Aer conventions cited in the plan:

- ``depolarizing_error(p, 1)`` after every single-qubit rotation:
  rho -> (1 - p) rho + p Tr_w(rho) (x) I/2
- ``depolarizing_error(p, 2)`` after every CNOT:
  rho -> (1 - p) rho + p Tr_{c,t}(rho) (x) I/4
- symmetric readout error e: each measured bit flips with probability e.

PennyLane's ``DepolarizingChannel(p_pl)`` uses a different parameterisation;
the equivalence is p_pl = 3p/4, which ``tests/aqr/test_quantum_sim.py`` checks.
Noise and finite shots are evaluation-only (trained policies are frozen), as the plan
requires: "Train VQQN under ideal simulation ... evaluate the frozen circuit under noise".
"""
from __future__ import annotations

import string
from dataclasses import dataclass

import torch

from aqr_webrl.quantum.circuits import (
    CircuitSpec,
    cnot_permutation,
    gate_angles,
    observable_matrix,
    rotation_matrices,
)


@dataclass(frozen=True)
class NoiseModel:
    one_qubit_error: float = 0.0
    two_qubit_error: float = 0.0
    readout_error: float = 0.0

    @property
    def is_ideal(self) -> bool:
        return (
            self.one_qubit_error == 0.0
            and self.two_qubit_error == 0.0
            and self.readout_error == 0.0
        )


def _apply_unitary_dm(rho: torch.Tensor, matrices: torch.Tensor, wire: int, qubits: int) -> torch.Tensor:
    batch = rho.shape[0]
    left = 1 << wire
    right = 1 << (qubits - 1 - wire)
    tensor = rho.reshape(batch, left, 2, right, left, 2, right)
    tensor = torch.einsum("bij,bajcdek->baicdek", matrices, tensor)
    tensor = torch.einsum("bajcdek,bfe->bajcdfk", tensor, matrices.conj())
    dim = 1 << qubits
    return tensor.reshape(batch, dim, dim)


def depolarize(rho: torch.Tensor, wires: tuple[int, ...], probability: float, qubits: int) -> torch.Tensor:
    """Qiskit-convention depolarizing channel on ``wires`` (one or two qubits)."""
    if probability <= 0.0:
        return rho
    batch = rho.shape[0]
    letters = string.ascii_letters
    rows = list(letters[:qubits])
    cols = list(letters[qubits : 2 * qubits])
    shape = (batch,) + (2,) * (2 * qubits)
    tensor = rho.reshape(shape)
    traced_cols = [rows[w] if w in wires else cols[w] for w in range(qubits)]
    kept_rows = [rows[w] for w in range(qubits) if w not in wires]
    kept_cols = [cols[w] for w in range(qubits) if w not in wires]
    reduced = torch.einsum(
        "Z" + "".join(rows) + "".join(traced_cols) + "->Z" + "".join(kept_rows) + "".join(kept_cols),
        tensor,
    )
    eye = torch.eye(2, dtype=rho.dtype, device=rho.device)
    operands = [reduced] + [eye for _ in wires]
    subscripts = ["Z" + "".join(kept_rows) + "".join(kept_cols)]
    subscripts += [rows[w] + cols[w] for w in wires]
    mixed = torch.einsum(
        ",".join(subscripts) + "->Z" + "".join(rows) + "".join(cols), *operands
    ) / float(2 ** len(wires))
    dim = 1 << qubits
    return (1.0 - probability) * rho + probability * mixed.reshape(batch, dim, dim)


def density_matrix_probabilities(
    spec: CircuitSpec,
    inputs: torch.Tensor,
    weights: torch.Tensor,
    scales: torch.Tensor,
    noise: NoiseModel,
) -> torch.Tensor:
    """Basis-state probabilities (before readout error) under gate noise."""
    batch = inputs.shape[0]
    dim = 1 << spec.qubits
    complex_dtype = torch.complex64 if inputs.dtype == torch.float32 else torch.complex128
    rho = torch.zeros(batch, dim, dim, device=inputs.device, dtype=complex_dtype)
    rho[:, 0, 0] = 1.0
    for op in spec.operations():
        if op.name == "CNOT":
            perm = cnot_permutation(spec.qubits, op.wires[0], op.wires[1], inputs.device)
            rho = rho[:, perm][:, :, perm]
            rho = depolarize(rho, op.wires, noise.two_qubit_error, spec.qubits)
            continue
        angles = gate_angles(op, inputs, weights, scales)
        matrices = rotation_matrices(op.name, angles).to(complex_dtype)
        rho = _apply_unitary_dm(rho, matrices, op.wires[0], spec.qubits)
        rho = depolarize(rho, op.wires, noise.one_qubit_error, spec.qubits)
    probabilities = torch.diagonal(rho, dim1=1, dim2=2).real.clamp_min(0.0)
    return probabilities / probabilities.sum(dim=1, keepdim=True)


def noisy_expectations(
    spec: CircuitSpec,
    probabilities: torch.Tensor,
    *,
    readout_error: float,
    shots: int | None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Expectations from basis probabilities with readout error and optional shots."""
    observables = observable_matrix(spec, probabilities.device, probabilities.dtype)
    if shots is None:
        expectations = probabilities @ observables
        if readout_error > 0.0:
            factor = 1.0 - 2.0 * readout_error
            orders = torch.tensor(
                [len(wires) for wires in spec.observable_wires()],
                device=probabilities.device,
                dtype=probabilities.dtype,
            )
            expectations = expectations * factor**orders
        return expectations
    samples = torch.multinomial(probabilities, shots, replacement=True, generator=generator)
    qubits = spec.qubits
    shifts = torch.arange(qubits - 1, -1, -1, device=probabilities.device)
    bits = (samples.unsqueeze(-1) >> shifts) & 1  # (B, shots, q)
    if readout_error > 0.0:
        flips = (
            torch.rand(bits.shape, device=bits.device, generator=generator) < readout_error
        ).long()
        bits = bits ^ flips
    signs = 1.0 - 2.0 * bits.to(probabilities.dtype)
    columns = []
    for wires in spec.observable_wires():
        product = signs[..., wires[0]]
        for wire in wires[1:]:
            product = product * signs[..., wire]
        columns.append(product.mean(dim=1))
    return torch.stack(columns, dim=1)
