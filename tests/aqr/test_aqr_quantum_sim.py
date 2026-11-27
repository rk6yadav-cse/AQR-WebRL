"""The batched PyTorch simulators must reproduce PennyLane exactly."""
import itertools
import math
import unittest

import torch

from aqr_webrl.quantum.circuits import CircuitSpec, expectation_values
from aqr_webrl.quantum.noise import NoiseModel, density_matrix_probabilities, noisy_expectations
from aqr_webrl.quantum.reference import reference_qnode


def _random_parameters(spec: CircuitSpec, batch: int, seed: int = 0, dtype=torch.float64):
    generator = torch.Generator().manual_seed(seed)
    inputs = (torch.rand(batch, spec.qubits, generator=generator, dtype=dtype) * 2 - 1) * math.pi
    weights = torch.randn(spec.weight_shape, generator=generator, dtype=dtype)
    scales = torch.randn(spec.scale_shape, generator=generator, dtype=dtype)
    return inputs, weights, scales


def _reference(spec, inputs, weights, scales, noise=None):
    node = reference_qnode(spec, noise)
    rows = [torch.stack(list(node(row, weights, scales))) for row in inputs]
    return torch.stack(rows).to(inputs.dtype)


SPECS = [
    CircuitSpec(qubits=q, layers=l, encoding=enc, entanglement=ent, observables=obs)
    for q, l, enc, ent, obs in itertools.product(
        (2, 4), (1, 2), ("angle", "reupload"), ("none", "linear", "ring"), ("z_zz",)
    )
] + [CircuitSpec(qubits=6, layers=2), CircuitSpec(qubits=3, layers=3, observables="z")]


class StatevectorMatchesPennyLane(unittest.TestCase):
    def test_expectations_match(self):
        for spec in SPECS:
            with self.subTest(spec=spec.label()):
                inputs, weights, scales = _random_parameters(spec, batch=5)
                ours = expectation_values(spec, inputs, weights, scales)
                reference = _reference(spec, inputs, weights, scales)
                self.assertEqual(ours.shape, (5, spec.measurement_count))
                torch.testing.assert_close(ours, reference, atol=1e-10, rtol=0)

    def test_gradients_match(self):
        spec = CircuitSpec(qubits=4, layers=2)
        inputs, weights, scales = _random_parameters(spec, batch=3, seed=1)
        readout = torch.randn(spec.measurement_count, dtype=torch.float64)

        def loss_of(values):
            return (values * readout).sum()

        grads = []
        for simulate in (
            lambda i, w, s: expectation_values(spec, i, w, s),
            lambda i, w, s: _reference(spec, i, w, s),
        ):
            i, w, s = (t.clone().requires_grad_(True) for t in (inputs, weights, scales))
            loss_of(simulate(i, w, s)).backward()
            grads.append((i.grad, w.grad, s.grad))
        for ours, reference in zip(*grads):
            torch.testing.assert_close(ours, reference, atol=1e-9, rtol=0)

    def test_float32_batched_on_available_device(self):
        spec = CircuitSpec(qubits=4, layers=2)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        inputs, weights, scales = _random_parameters(spec, batch=257, dtype=torch.float32)
        ours = expectation_values(spec, inputs.to(device), weights.to(device), scales.to(device))
        reference = expectation_values(spec, inputs.double(), weights.double(), scales.double())
        torch.testing.assert_close(ours.cpu().double(), reference, atol=2e-5, rtol=0)

    def test_resource_counts(self):
        resources = CircuitSpec(qubits=4, layers=2).resources()
        self.assertEqual(resources["circuit_parameters"], 40)
        self.assertEqual(resources["rotation_gate_count"], 40)
        self.assertEqual(resources["cnot_gate_count"], 8)
        self.assertEqual(resources["measurement_count"], 8)
        angle = CircuitSpec(qubits=4, layers=2, encoding="angle", entanglement="none")
        self.assertEqual(angle.trainable_parameters, 24 + 8)
        self.assertEqual(angle.resources()["cnot_gate_count"], 0)


class DensityMatrixMatchesPennyLane(unittest.TestCase):
    def test_noiseless_density_matrix_equals_statevector(self):
        spec = CircuitSpec(qubits=4, layers=2)
        inputs, weights, scales = _random_parameters(spec, batch=4)
        probabilities = density_matrix_probabilities(spec, inputs, weights, scales, NoiseModel())
        ours = noisy_expectations(spec, probabilities, readout_error=0.0, shots=None)
        torch.testing.assert_close(ours, expectation_values(spec, inputs, weights, scales), atol=1e-10, rtol=0)

    def test_noisy_expectations_match_default_mixed(self):
        noise = NoiseModel(one_qubit_error=0.02, two_qubit_error=0.05, readout_error=0.03)
        for spec in (CircuitSpec(qubits=3, layers=2), CircuitSpec(qubits=4, layers=1, entanglement="linear")):
            with self.subTest(spec=spec.label()):
                inputs, weights, scales = _random_parameters(spec, batch=3, seed=2)
                probabilities = density_matrix_probabilities(spec, inputs, weights, scales, noise)
                ours = noisy_expectations(spec, probabilities, readout_error=noise.readout_error, shots=None)
                reference = _reference(spec, inputs, weights, scales, noise)
                # default.mixed itself deviates from default.qubit by ~4e-8 even with
                # zero noise, so 1e-6 is the tightest meaningful tolerance here.
                torch.testing.assert_close(ours, reference, atol=1e-6, rtol=0)

    def test_noise_shrinks_expectations(self):
        spec = CircuitSpec(qubits=4, layers=2)
        inputs, weights, scales = _random_parameters(spec, batch=64, seed=3)
        clean = expectation_values(spec, inputs, weights, scales).abs().mean()
        probabilities = density_matrix_probabilities(
            spec, inputs, weights, scales, NoiseModel(0.05, 0.1, 0.05)
        )
        noisy = noisy_expectations(spec, probabilities, readout_error=0.05, shots=None).abs().mean()
        self.assertLess(float(noisy), float(clean))

    def test_shot_estimates_are_unbiased(self):
        spec = CircuitSpec(qubits=4, layers=2)
        inputs, weights, scales = _random_parameters(spec, batch=2, seed=4)
        probabilities = density_matrix_probabilities(spec, inputs, weights, scales, NoiseModel(readout_error=0.02))
        exact = noisy_expectations(spec, probabilities, readout_error=0.02, shots=None)
        generator = torch.Generator().manual_seed(0)
        estimate = noisy_expectations(
            spec, probabilities, readout_error=0.02, shots=200_000, generator=generator
        )
        torch.testing.assert_close(estimate, exact, atol=0.01, rtol=0)


if __name__ == "__main__":
    unittest.main()
