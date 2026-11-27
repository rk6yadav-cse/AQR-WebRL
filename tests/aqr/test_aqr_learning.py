"""Replay importance weights, n-step returns and DQN updates for every method."""
import random
import unittest

import numpy as np
import torch

from aqr_fixtures import click_button_observation, enter_text_observation
from aqr_webrl.agents.dqn import DQNLearner, parameter_groups
from aqr_webrl.agents.replay import PrioritizedReplay, Transition, n_step_transitions
from aqr_webrl.config import ExperimentConfig, resolve_methods
from aqr_webrl.env.encoding import collate, encode_observation
from aqr_webrl.models.factory import KNOWN_METHODS, build_model
from aqr_webrl.models.segments import segment_argmax, segment_max, segment_rank
from hvqqn.env.candidate_actions import generate_candidates


def _encoded(observation):
    return encode_observation(observation, generate_candidates(observation))


def _filled_replay(size=40):
    replay = PrioritizedReplay(100)
    states = [_encoded(click_button_observation("TWO")), _encoded(enter_text_observation())]
    for index in range(size):
        state = states[index % 2]
        replay.add(
            Transition(
                state=state,
                action_index=index % state.num_actions,
                reward=1.0 if index % 5 == 0 else -0.1,
                next_state=None if index % 3 == 0 else states[(index + 1) % 2],
                discount=0.99**3,
                done=index % 3 == 0,
                success=index % 5 == 0,
            )
        )
    return replay


class ReplayTests(unittest.TestCase):
    def test_importance_weights_and_success_oversampling(self):
        replay = _filled_replay()
        rng = np.random.default_rng(0)
        indices, transitions, weights = replay.sample(32, rng, alpha=0.6, beta=0.4, success_fraction=0.5)
        self.assertEqual(len(transitions), 32)
        self.assertAlmostEqual(float(weights.max()), 1.0, places=6)
        self.assertTrue((weights > 0).all())
        self.assertGreaterEqual(sum(t.success for t in transitions), 16)
        replay.update_priorities(indices, np.full(len(indices), 5.0))
        self.assertEqual(replay._max_priority, 5.0)

    def test_uniform_when_alpha_zero_gives_unit_weights(self):
        replay = _filled_replay()
        _, _, weights = replay.sample(16, np.random.default_rng(1), alpha=0.0, beta=1.0, success_fraction=0.0)
        np.testing.assert_allclose(weights, np.ones(16), atol=1e-6)

    def test_n_step_returns(self):
        s = [_encoded(click_button_observation()) for _ in range(4)]
        steps = [(s[0], 0, 0.1, False), (s[1], 1, 0.2, False), (s[2], 0, 1.0, True)]
        transitions = n_step_transitions(steps, None, gamma=0.5, n_step=2, success=True, task_id="t")
        self.assertAlmostEqual(transitions[0].reward, 0.1 + 0.5 * 0.2)
        self.assertIs(transitions[0].next_state, s[2])
        self.assertAlmostEqual(transitions[0].discount, 0.25)
        self.assertTrue(transitions[1].done)
        self.assertIsNone(transitions[1].next_state)
        truncated = n_step_transitions(steps[:2], s[3], gamma=0.5, n_step=3, success=False, task_id="t")
        self.assertIs(truncated[0].next_state, s[3])
        self.assertFalse(truncated[0].done)


class SegmentTests(unittest.TestCase):
    def test_segment_ops(self):
        batch = collate([_encoded(click_button_observation()), _encoded(enter_text_observation())])
        values = torch.arange(batch.num_actions, dtype=torch.float32)
        maxima = segment_max(values, batch)
        best = segment_argmax(values, batch)
        self.assertEqual(best.tolist(), [int(batch.action_offsets[1]) - 1, batch.num_actions - 1])
        self.assertEqual(maxima.tolist(), [float(i) for i in best.tolist()])
        ranks = segment_rank(values, batch)
        self.assertEqual(int(ranks[best[0]]), 0)


class LearnerTests(unittest.TestCase):
    def test_update_runs_for_every_method(self):
        for name in KNOWN_METHODS:
            if name == "random":
                continue
            with self.subTest(method=name):
                torch.manual_seed(0)
                config = ExperimentConfig(methods=[name])
                method = resolve_methods(config)[0]
                learner = DQNLearner(
                    build_model(method),
                    dqn=method.dqn,
                    gate=method.gate,
                    device=torch.device("cpu"),
                    total_interactions=1000,
                )
                before = [p.detach().clone() for p in learner.model.parameters()]
                replay = _filled_replay()
                metrics = learner.update(replay, np.random.default_rng(0), interactions=10)
                self.assertTrue(np.isfinite(metrics["td_loss"]))
                changed = any(not torch.equal(b, p) for b, p in zip(before, learner.model.parameters()))
                self.assertTrue(changed)
                action = learner.act(_encoded(click_button_observation()), 0.0, random.Random(0))
                self.assertGreaterEqual(action, 0)

    def test_gate_warmup_then_cost_loss(self):
        config = ExperimentConfig(methods=["aqr_dqn"])
        method = resolve_methods(config)[0]
        from dataclasses import replace

        method = replace(method, gate=replace(method.gate, warmup_updates=2, compute_cost_weight=1.0))
        learner = DQNLearner(build_model(method), dqn=method.dqn, gate=method.gate, device=torch.device("cpu"), total_interactions=100)
        replay = _filled_replay()
        rng = np.random.default_rng(0)
        first = learner.update(replay, rng, 1)
        self.assertAlmostEqual(first["total_loss"], first["td_loss"], places=6)
        learner.update(replay, rng, 2)
        self.assertFalse(learner.model.gate_warmup)
        later = learner.update(replay, rng, 3)
        self.assertGreater(later["total_loss"], later["td_loss"])

    def test_gate_calibration_hits_the_requested_budget(self):
        from aqr_webrl.models.adaptive_gate import calibrated_threshold
        from aqr_webrl.training.train import gate_calibration_samples

        torch.manual_seed(1)
        method = resolve_methods(ExperimentConfig(methods=["aqr_dqn"]))[0]
        model = build_model(method).eval()
        model.gate_warmup = False
        with torch.no_grad():  # spread gate values so quantiles are well defined
            model.gate.net[-1].weight.mul_(50.0)
        replay = _filled_replay()
        samples = gate_calibration_samples(model, replay, torch.device("cpu"), states=100)
        states = replay.recent_states(100)
        self.assertEqual(samples.numel(), sum(s.num_actions for s in states))
        for budget in (0.25, 0.5):
            model.eval_threshold = calibrated_threshold(samples, budget, 0.5)
            opened = before = model.branch.calls["eval"]
            model(collate(states), rows=None, phase="eval")
            opened = model.branch.calls["eval"] - before
            self.assertAlmostEqual(opened / samples.numel(), budget, delta=0.15)

    def test_parameter_groups_give_fourier_and_circuit_the_same_rate(self):
        for name in ("vqqn_dqn", "fourier_dqn"):
            method = resolve_methods(ExperimentConfig(methods=[name]))[0]
            groups = {g["name"]: g for g in parameter_groups(build_model(method), method.dqn)}
            self.assertEqual(sum(p.numel() for p in groups["core"]["params"]), 40)
            self.assertEqual(groups["core"]["lr"], method.dqn.branch_learning_rate)


if __name__ == "__main__":
    unittest.main()
