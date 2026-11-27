import unittest

import torch

from hvqqn.config import ModelConfig
from hvqqn.env.candidate_actions import generate_candidates
from hvqqn.env.encoding import encode_state
from hvqqn.models.networks import build_q_network
from fixtures import fake_observation


class ModelTests(unittest.TestCase):
    def test_mlp_and_gnn_forward_shapes(self):
        observation = fake_observation()
        candidates = generate_candidates(observation)
        encoded = encode_state(observation, candidates)
        config = ModelConfig(hidden_dim=32, gnn_dim=32, gnn_layers=1)

        for method in ("mlp_dqn", "gnn_dqn"):
            model = build_q_network(method, config)
            q_values = model(encoded)
            self.assertEqual(q_values.shape, torch.Size([len(candidates)]))

    def test_vqqn_forward_shape(self):
        observation = fake_observation()
        candidates = generate_candidates(observation)[:2]
        encoded = encode_state(observation, candidates)
        config = ModelConfig(
            hidden_dim=16,
            gnn_dim=16,
            gnn_layers=1,
            vqqn_qubits=4,
            vqqn_layers=1,
        )

        model = build_q_network("vqqn_dqn", config)
        q_values = model(encoded)

        self.assertEqual(q_values.shape, torch.Size([len(candidates)]))


if __name__ == "__main__":
    unittest.main()
