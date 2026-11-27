import unittest

from hvqqn.env.candidate_actions import generate_candidates
from hvqqn.env.encoding import (
    ACTION_FEATURE_DIM,
    AUX_FEATURE_DIM,
    NODE_FEATURE_DIM,
    encode_state,
)
from fixtures import fake_observation


class EncodingTests(unittest.TestCase):
    def test_encode_state_shapes(self):
        observation = fake_observation()
        candidates = generate_candidates(observation)

        encoded = encode_state(observation, candidates)

        self.assertEqual(encoded.node_features.shape[1], NODE_FEATURE_DIM)
        self.assertEqual(encoded.action_features.shape[1], ACTION_FEATURE_DIM)
        self.assertEqual(encoded.aux_features.shape[0], AUX_FEATURE_DIM)
        self.assertEqual(encoded.edge_index.shape[0], 2)
        self.assertEqual(encoded.action_features.shape[0], len(candidates))


if __name__ == "__main__":
    unittest.main()
