"""Encoding fixes, perturbations, configuration layering and statistics."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from aqr_fixtures import click_button_observation, enter_text_observation
from aqr_webrl.analysis.stats import holm, minimum_attainable_p, sign_flip_p_value
from aqr_webrl.config import load_config, resolve_methods
from aqr_webrl.env.encoding import (
    ACTION_FEATURE_DIM,
    NODE_FEATURE_DIM,
    collate,
    encode_observation,
)
from aqr_webrl.env.grounding import match_features
from aqr_webrl.env.perturbations import apply_observation_perturbation, paraphrase, _sample_params
from hvqqn.env.candidate_actions import generate_candidates
import random


class EncodingTests(unittest.TestCase):
    def test_leaf_and_targeted_flags_no_longer_trigger_selected_feature(self):
        observation = click_button_observation()
        candidate = generate_candidates(observation)[0]
        element = dict(observation["dom_elements"][2])
        element["flags"] = np.array([0, 0, 1, 1], dtype=np.int8)  # targeted + leaf
        self.assertEqual(match_features(observation, candidate, element)[12], 0.0)
        element["flags"] = np.array([0, 1, 0, 0], dtype=np.int8)  # tampered
        self.assertEqual(match_features(observation, candidate, element)[12], 1.0)

    def test_shapes_and_collate_offsets(self):
        states = [
            encode_observation(o, generate_candidates(o))
            for o in (click_button_observation(), enter_text_observation())
        ]
        self.assertEqual(states[0].node_features.shape[1], NODE_FEATURE_DIM)
        self.assertEqual(states[0].action_features.shape[1], ACTION_FEATURE_DIM)
        batch = collate(states)
        self.assertEqual(batch.num_actions, sum(s.num_actions for s in states))
        first_nodes = states[0].node_features.shape[0]
        self.assertTrue((batch.action_node[states[0].num_actions:] >= first_nodes).all())
        self.assertEqual(int(batch.edge_index.max()), batch.node_features.shape[0] - 1)


class PerturbationTests(unittest.TestCase):
    def test_observation_perturbations_preserve_semantics(self):
        observation = click_button_observation("TWO")
        params = _sample_params("combined", random.Random(3))
        perturbed = apply_observation_perturbation(observation, params)
        self.assertEqual(perturbed["fields"], observation["fields"])
        self.assertNotEqual(perturbed["utterance"], observation["utterance"])
        self.assertEqual(
            sorted(e["ref"] for e in perturbed["dom_elements"]),
            sorted(e["ref"] for e in observation["dom_elements"]),
        )
        moved = {e["ref"]: float(e["left"][0]) for e in perturbed["dom_elements"]}
        original = {e["ref"]: float(e["left"][0]) for e in observation["dom_elements"]}
        self.assertNotEqual(moved, original)
        texts = sorted(c.text for c in generate_candidates(perturbed) if c.tag == "button")
        self.assertEqual(texts, ["ONE", "THREE", "TWO"])

    def test_paraphrase(self):
        self.assertEqual(paraphrase('Click on the "ONE" button.', "Please ", " Thanks.", True), 'Please press on the "ONE" button. Thanks.')


class ConfigTests(unittest.TestCase):
    def _write(self, folder: Path, name: str, data: dict) -> Path:
        path = folder / name
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
        return path

    def test_extends_overrides_hparams_and_grid(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            hparams = self._write(folder, "hp.yaml", {"methods": {"gnn_dqn": {"dqn": {"gamma": 0.9}}}})
            self._write(folder, "base.yaml", {"methods": ["gnn_dqn"], "dqn": {"batch_size": 16}})
            child = self._write(
                folder,
                "child.yaml",
                {
                    "extends": "base.yaml",
                    "methods": ["gnn_dqn", "aqr_dqn"],
                    "hparams_file": str(hparams),
                    "method_overrides": {"aqr_dqn": {"gate": {"budget": 0.3}}},
                },
            )
            methods = {m.name: m for m in resolve_methods(load_config(child))}
            self.assertEqual(methods["gnn_dqn"].dqn.gamma, 0.9)
            self.assertEqual(methods["gnn_dqn"].dqn.batch_size, 16)
            self.assertEqual(methods["aqr_dqn"].dqn.gamma, 0.99)
            self.assertEqual(methods["aqr_dqn"].gate.budget, 0.3)
            grid = self._write(folder, "grid.yaml", {"methods": ["gnn_dqn"], "tuning": {"grid": {"dqn.gamma": [0.9, 0.99], "model.head_norm": ["none", "layernorm"]}}})
            variants = resolve_methods(load_config(grid))
            self.assertEqual(len(variants), 4)
            self.assertEqual({v.base_method for v in variants}, {"gnn_dqn"})

    def test_validation_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaises(ValueError):
                load_config(self._write(folder, "a.yaml", {"methods": ["nope_dqn"]}))
            with self.assertRaises(ValueError):
                load_config(self._write(folder, "b.yaml", {"heldout_tasks": ["miniwob/click-link-v1"]}))
            with self.assertRaises(ValueError):
                load_config(self._write(folder, "c.yaml", {"dqn": {"gama": 0.9}}))


class StatsTests(unittest.TestCase):
    def test_exact_sign_flip(self):
        diffs = [0.1, 0.2, 0.3, 0.4, 0.5]
        self.assertAlmostEqual(sign_flip_p_value(diffs), 2 / 32)
        self.assertAlmostEqual(sign_flip_p_value(diffs, alternative="greater"), 1 / 32)
        self.assertAlmostEqual(minimum_attainable_p(5), 2 / 32)
        self.assertLess(minimum_attainable_p(10), 0.01)
        self.assertEqual(sign_flip_p_value([0.0, 0.0]), 1.0)

    def test_holm(self):
        self.assertEqual(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


if __name__ == "__main__":
    unittest.main()
