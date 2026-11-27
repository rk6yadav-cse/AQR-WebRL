"""Model construction, batching, capacity matching and circuit-skip accounting."""
import unittest
from dataclasses import replace

import torch

from aqr_fixtures import click_button_observation, enter_text_observation
from aqr_webrl.config import ExperimentConfig, resolve_methods
from aqr_webrl.env.encoding import collate, encode_observation
from aqr_webrl.models.factory import (
    KNOWN_METHODS,
    build_model,
    matched_target_parameters,
    parameter_breakdown,
)
from aqr_webrl.models.networks import AdaptiveResidualQNetwork
from hvqqn.env.candidate_actions import generate_candidates

LEARNED = [m for m in KNOWN_METHODS if m != "random"]


def _states():
    observations = [click_button_observation("TWO"), enter_text_observation(), click_button_observation("ONE", ("ONE", "SIX"))]
    return [encode_observation(obs, generate_candidates(obs)) for obs in observations]


def _method(name: str, **gate):
    config = ExperimentConfig(methods=[name])
    method = resolve_methods(config)[0]
    if gate:
        method = replace(method, gate=replace(method.gate, **gate))
    return method


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_every_method_builds_and_scores_all_candidates(self):
        states = _states()
        batch = collate(states)
        for name in LEARNED:
            with self.subTest(method=name):
                model = build_model(_method(name, random_rate=1.0)).eval()
                output = model(batch, rows=None, phase="eval")
                self.assertEqual(output.q.shape, (batch.num_actions,))
                self.assertTrue(torch.isfinite(output.q).all())

    def test_batched_forward_matches_single_state_forward(self):
        states = _states()
        batch = collate(states)
        for name in LEARNED:
            if name == "aqr_random_gate_dqn":
                continue  # stochastic gate
            with self.subTest(method=name):
                model = build_model(_method(name)).eval()
                if isinstance(model, AdaptiveResidualQNetwork):
                    model.gate_warmup = False
                batched = model(batch, rows=None, phase="eval").q
                single = torch.cat([model(collate([s]), rows=None, phase="eval").q for s in states])
                torch.testing.assert_close(batched, single, atol=1e-5, rtol=1e-5)

    def test_rows_selects_subset_consistently(self):
        batch = collate(_states())
        model = build_model(_method("residual_vqqn_dqn")).eval()
        full = model(batch, rows=None, phase="eval").q
        rows = torch.tensor([0, batch.num_actions - 1])
        torch.testing.assert_close(model(batch, rows=rows, phase="eval").q, full[rows])

    def test_parameter_matching_and_fourier_core(self):
        method = _method("gnn_matched_dqn")
        target = matched_target_parameters(method)
        vqqn = parameter_breakdown(build_model(_method("vqqn_dqn")))
        matched = parameter_breakdown(build_model(method))
        self.assertEqual(target, vqqn["branch_parameters"])
        self.assertLess(abs(matched["classical_head_parameters"] - target) / target, 0.01)
        fourier = parameter_breakdown(build_model(_method("fourier_dqn")))
        self.assertEqual(vqqn["quantum_circuit_parameters"], 40)
        self.assertEqual(fourier["branch_core_parameters"], 40)
        self.assertEqual(fourier["branch_parameters"], vqqn["branch_parameters"])
        self.assertEqual(fourier["quantum_circuit_parameters"], 0)

    def test_hard_gate_skips_circuit_calls(self):
        batch = collate(_states())
        model = build_model(_method("aqr_dqn")).eval()
        model.gate_warmup = False
        model.eval_threshold = 2.0  # sigmoid never exceeds 1 -> every row closed
        before = model.branch.calls["eval"]
        closed = model(batch, rows=None, phase="eval")
        self.assertEqual(model.branch.calls["eval"], before)
        torch.testing.assert_close(closed.q, model.head(model.encoder(batch)))
        model.eval_threshold = -1.0  # every row open
        model(batch, rows=None, phase="eval")
        self.assertEqual(model.branch.calls["eval"] - before, batch.num_actions)

    def test_soft_gate_during_training_and_warmup(self):
        batch = collate(_states())
        model = build_model(_method("aqr_dqn"))
        self.assertTrue(model.gate_warmup)
        output = model(batch, rows=None, phase="train")
        self.assertEqual(output.gate_all.shape, (batch.num_actions,))
        self.assertTrue(((output.gate_all > 0) & (output.gate_all < 1)).all())
        self.assertEqual(model.branch.calls["train"], batch.num_actions)

    def test_random_gate_rates_and_shortlist(self):
        batch = collate(_states())
        closed = build_model(_method("aqr_random_gate_dqn", random_rate=0.0)).eval()
        closed(batch, rows=None, phase="eval")
        self.assertEqual(closed.branch.calls["eval"], 0)
        shortlist = build_model(_method("aqr_shortlist_dqn", shortlist_k=1)).eval()
        shortlist.gate_warmup = False
        shortlist.eval_threshold = -1.0
        shortlist(batch, rows=None, phase="eval")
        self.assertEqual(shortlist.branch.calls["eval"], batch.num_graphs)

    def test_circuit_ablation_variants_build(self):
        for quantum in (
            {"qubits": 6, "layers": 2},
            {"qubits": 2, "layers": 4, "entanglement": "linear"},
            {"qubits": 4, "layers": 1, "encoding": "angle", "entanglement": "none"},
        ):
            with self.subTest(quantum=quantum):
                method = _method("vqqn_dqn")
                method = replace(method, quantum=replace(method.quantum, **quantum))
                model = build_model(method)
                q = model(collate(_states()), rows=None, phase="eval").q
                self.assertTrue(torch.isfinite(q).all())


if __name__ == "__main__":
    unittest.main()
