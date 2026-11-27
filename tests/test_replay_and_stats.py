import random
import unittest

from hvqqn.agents.replay_buffer import ReplayBuffer, Transition
from hvqqn.analysis.statistics import bootstrap_mean_ci, holm_correction
from hvqqn.env.candidate_actions import generate_candidates
from fixtures import fake_observation


class ReplayAndStatsTests(unittest.TestCase):
    def test_replay_buffer_sample(self):
        observation = fake_observation()
        action = generate_candidates(observation)[0]
        replay = ReplayBuffer(capacity=2)
        replay.add(Transition(observation, action, 0.0, observation, False))
        replay.add(Transition(observation, action, 1.0, observation, True))
        replay.add(Transition(observation, action, -1.0, observation, True))

        self.assertEqual(len(replay), 2)
        self.assertEqual(len(replay.sample(10, random.Random(0))), 2)

    def test_statistics_helpers(self):
        center, low, high = bootstrap_mean_ci([0.0, 1.0, 1.0], samples=100, seed=0)
        self.assertGreaterEqual(center, low)
        self.assertLessEqual(center, high)
        self.assertEqual(len(holm_correction([0.01, 0.04, 0.2])), 3)


if __name__ == "__main__":
    unittest.main()
