"""PennyLane reference implementation of the AQR circuit (tests and audits only).

The batched PyTorch simulators in ``circuits.py`` and ``noise.py`` are validated
against this QNode, so the paper can state that the fast simulator reproduces
PennyLane's ``default.qubit`` / ``default.mixed`` results to numerical precision.
"""
from __future__ import annotations

import itertools

import numpy as np
import pennylane as qml

from aqr_webrl.quantum.circuits import CircuitSpec
from aqr_webrl.quantum.noise import NoiseModel

_PAULIS = {
    "I": np.eye(2),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}


def two_qubit_depolarizing_kraus(probability: float) -> list[np.ndarray]:
    """Kraus operators of the Qiskit two-qubit depolarizing channel."""
    kraus = []
    for left, right in itertools.product("IXYZ", repeat=2):
        weight = 1.0 - 15.0 * probability / 16.0 if left == right == "I" else probability / 16.0
        kraus.append(np.sqrt(weight) * np.kron(_PAULIS[left], _PAULIS[right]))
    return kraus


def reference_qnode(spec: CircuitSpec, noise: NoiseModel | None = None, *, interface: str = "torch"):
    noisy = noise is not None and not noise.is_ideal
    device = qml.device("default.mixed" if noisy else "default.qubit", wires=spec.qubits)
    pairs_kraus = (
        two_qubit_depolarizing_kraus(noise.two_qubit_error)
        if noisy and noise.two_qubit_error > 0
        else None
    )

    def circuit(inputs, weights, scales):
        for op in spec.operations():
            if op.name == "CNOT":
                qml.CNOT(wires=list(op.wires))
                if pairs_kraus is not None:
                    qml.QubitChannel(pairs_kraus, wires=list(op.wires))
                continue
            layer, wire, slot = op.index
            if op.source == "input":
                angle = scales[layer, wire, slot] * inputs[wire]
            else:
                angle = weights[layer, wire, slot]
            getattr(qml, op.name)(angle, wires=wire)
            if noisy and noise.one_qubit_error > 0:
                qml.DepolarizingChannel(0.75 * noise.one_qubit_error, wires=wire)
        if noisy and noise.readout_error > 0:
            for wire in range(spec.qubits):
                qml.BitFlip(noise.readout_error, wires=wire)
        measurements = []
        for wires in spec.observable_wires():
            observable = qml.PauliZ(wires[0])
            for wire in wires[1:]:
                observable = observable @ qml.PauliZ(wire)
            measurements.append(qml.expval(observable))
        return measurements

    return qml.QNode(circuit, device, interface=interface, diff_method="backprop")
