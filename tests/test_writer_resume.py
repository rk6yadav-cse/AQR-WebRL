import random
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from hvqqn.agents.dqn_agent import DQNAgent
from hvqqn.agents.replay_buffer import ReplayBuffer
from hvqqn.config import DQNConfig, ModelConfig
from hvqqn.models.networks import build_q_network
from hvqqn.results.writer import PaperResultWriter
from hvqqn.training.train_dqn import (
    _load_recovery_checkpoint,
    _save_recovery_checkpoint,
)


class PaperWriterResumeTests(unittest.TestCase):
    def test_prune_run_rows_archives_stale_partial_rows(self):
        with TemporaryDirectory() as tmp:
            writer = PaperResultWriter(Path(tmp))
            writer.write_training(
                {
                    "run_id": "stale",
                    "config_name": "cfg",
                    "task_id": "task",
                    "algorithm": "vqqn_dqn",
                    "seed": 0,
                    "env_step": 1,
                }
            )
            writer.write_training(
                {
                    "run_id": "keep",
                    "config_name": "cfg",
                    "task_id": "task",
                    "algorithm": "vqqn_dqn",
                    "seed": 0,
                    "env_step": 2,
                }
            )

            self.assertTrue(writer.has_run_rows("stale"))
            removed = writer.prune_run_rows("stale")

            self.assertEqual(removed["training_metrics.csv"], 1)
            self.assertFalse(writer.has_run_rows("stale"))
            self.assertTrue(writer.has_run_rows("keep"))
            backups = list(writer.raw_dir.glob("training_metrics.pruned_*.csv"))
            self.assertEqual(len(backups), 1)

    def test_recovery_checkpoint_roundtrip(self):
        with TemporaryDirectory() as tmp:
            model_config = ModelConfig(hidden_dim=16)
            dqn_config = DQNConfig(batch_size=2, learning_starts=2)
            agent = DQNAgent(
                build_q_network("mlp_dqn", model_config),
                gamma=0.99,
                learning_rate=1e-3,
                batch_size=2,
                learning_starts=2,
                grad_clip_norm=1.0,
                device=torch.device("cpu"),
            )
            path = Path(tmp) / "latest.pt"

            _save_recovery_checkpoint(
                path=path,
                task_id="miniwob/click-button-v1",
                method="mlp_dqn",
                seed=0,
                interactions=123,
                episode=45,
                rewards=[1.0, -1.0],
                agent=agent,
                replay=ReplayBuffer(10),
                rng=random.Random(0),
                model_config=model_config,
                dqn_config=dqn_config,
                next_eval_at=500,
                next_checkpoint_at=500,
                interrupted=False,
            )

            loaded = _load_recovery_checkpoint(
                resume_path=path,
                task_id="miniwob/click-button-v1",
                method="mlp_dqn",
                seed=0,
                agent=agent,
                device=torch.device("cpu"),
            )

            self.assertEqual(loaded["interactions"], 123)
            self.assertEqual(loaded["episode"], 45)
            self.assertIsInstance(loaded["replay"], ReplayBuffer)


if __name__ == "__main__":
    unittest.main()
