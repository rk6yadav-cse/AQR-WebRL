"""Batched Double DQN with the AQR cost-aware objective.

    L_total = L_TD + lambda_C * L_compute + lambda_G * L_gate (+ lambda_B * L_binarize)

- L_TD: importance-weighted Huber loss on n-step Double-DQN targets.
- L_compute = E[g] over every candidate of the sampled states (expected quantum use).
- L_gate = (E[g] - budget)^2 when a quantum-use budget is configured.
- L_binarize = E[g (1 - g)] keeps the soft gate close to the hard inference decision.

Gate losses are active only for the learned gate and only after the warm-up period in
which the gate is forced open so the quantum branch can start learning.
"""
from __future__ import annotations

import copy
import random

import numpy as np
import torch
from torch import nn

from aqr_webrl.agents.replay import PrioritizedReplay
from aqr_webrl.config import DQNConfig, GateConfig
from aqr_webrl.env.encoding import EncodedState, collate
from aqr_webrl.models.networks import AdaptiveResidualQNetwork, QNetwork
from aqr_webrl.models.segments import segment_argmax


class DQNLearner:
    def __init__(
        self,
        model: QNetwork,
        *,
        dqn: DQNConfig,
        gate: GateConfig,
        device: torch.device,
        total_interactions: int,
    ):
        self.model = model.to(device)
        self.target = copy.deepcopy(self.model)
        self.target.eval()
        self.dqn = dqn
        self.gate_config = gate
        self.device = device
        self.total_interactions = max(1, int(total_interactions))
        self.optimizer = torch.optim.Adam(parameter_groups(self.model, dqn))
        self.loss_fn = nn.SmoothL1Loss(reduction="none")
        self.gradient_updates = 0
        self._sync_warmup()

    @property
    def adaptive(self) -> AdaptiveResidualQNetwork | None:
        return self.model if isinstance(self.model, AdaptiveResidualQNetwork) else None

    def act(self, state: EncodedState, epsilon: float, rng: random.Random, *, phase: str = "act") -> int:
        if state.num_actions == 0:
            raise ValueError("act() needs at least one candidate")
        if rng.random() < epsilon:
            return rng.randrange(state.num_actions)
        return self.greedy(state, phase=phase)

    @torch.no_grad()
    def greedy(self, state: EncodedState, *, phase: str = "eval", model: QNetwork | None = None) -> int:
        network = model or self.model
        batch = collate([state], self.device)
        return int(torch.argmax(network(batch, rows=None, phase=phase).q).item())

    def update(
        self,
        replay: PrioritizedReplay,
        np_rng: np.random.Generator,
        interactions: int,
        *,
        diagnostics: bool = True,
    ) -> dict[str, float]:
        dqn = self.dqn
        progress = min(1.0, interactions / self.total_interactions)
        beta = dqn.priority_beta_start + progress * (dqn.priority_beta_end - dqn.priority_beta_start)
        indices, transitions, weights = replay.sample(
            dqn.batch_size,
            np_rng,
            alpha=dqn.priority_alpha,
            beta=beta,
            success_fraction=dqn.success_replay_fraction,
        )
        batch = collate([t.state for t in transitions], self.device)
        chosen_rows = batch.action_offsets[:-1] + torch.tensor(
            [t.action_index for t in transitions], device=self.device
        )
        output = self.model(batch, rows=chosen_rows, phase="train")
        predictions = output.q
        targets = self._targets(transitions)
        td_errors = targets - predictions
        weight_tensor = torch.as_tensor(weights, device=self.device)
        td_loss = (weight_tensor * self.loss_fn(predictions, targets)).mean()
        loss = td_loss
        gate_metrics = {}
        if self.adaptive is not None and self.adaptive.gate is not None and output.gate_all is not None:
            gate_all = output.gate_all
            gate_mean = gate_all.mean()
            gate_metrics["gate_mean"] = float(gate_mean.detach())
            if not self.adaptive.gate_warmup:
                cfg = self.gate_config
                loss = loss + cfg.compute_cost_weight * gate_mean
                if cfg.budget is not None and cfg.budget_weight > 0:
                    loss = loss + cfg.budget_weight * (gate_mean - cfg.budget) ** 2
                if cfg.binarize_weight > 0:
                    loss = loss + cfg.binarize_weight * (gate_all * (1 - gate_all)).mean()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        max_norm = dqn.grad_clip_norm if dqn.grad_clip_norm > 0 else float("inf")
        gradient_norm = float(nn.utils.clip_grad_norm_(self.model.parameters(), max_norm))
        branch_diagnostics = (
            self.model.branch.diagnostics() if diagnostics and self.model.branch is not None else {}
        )
        self.optimizer.step()
        self.gradient_updates += 1
        self._sync_warmup()
        replay.update_priorities(indices, td_errors.detach().abs().cpu().numpy() + 1e-6)
        q_detached = predictions.detach()
        return {
            "td_loss": float(td_loss.detach()),
            "total_loss": float(loss.detach()),
            "mean_abs_td_error": float(td_errors.detach().abs().mean()),
            "mean_q_value": float(q_detached.mean()),
            "max_q_value": float(q_detached.max()),
            "std_q_value": float(q_detached.std(unbiased=False)),
            "gradient_norm": gradient_norm,
            "priority_beta": beta,
            "mean_is_weight": float(weights.mean()),
            "gradient_update": float(self.gradient_updates),
            **gate_metrics,
            **{k: v for k, v in output.stats.items() if k in {"open_fraction", "residual_scale"}},
            **{f"branch_{k}": v for k, v in branch_diagnostics.items()},
        }

    @torch.no_grad()
    def _targets(self, transitions) -> torch.Tensor:
        rewards = torch.tensor([t.reward for t in transitions], device=self.device, dtype=torch.float32)
        bootstrap_positions = [i for i, t in enumerate(transitions) if t.next_state is not None and t.next_state.num_actions > 0]
        if not bootstrap_positions:
            return rewards
        next_batch = collate([transitions[i].next_state for i in bootstrap_positions], self.device)
        online = self.model(next_batch, rows=None, phase="target").q
        best_rows = segment_argmax(online, next_batch)
        target_q = self.target(next_batch, rows=best_rows, phase="target").q
        discounts = torch.tensor(
            [transitions[i].discount for i in bootstrap_positions], device=self.device, dtype=torch.float32
        )
        positions = torch.tensor(bootstrap_positions, device=self.device)
        return rewards.index_add(0, positions, discounts * target_q)

    def sync_target(self) -> None:
        self.target.load_state_dict(self.model.state_dict())
        self._sync_warmup()

    def target_difference(self) -> float:
        total, count = 0.0, 0
        with torch.no_grad():
            for online, target in zip(self.model.parameters(), self.target.parameters()):
                diff = (online - target).float()
                total += float((diff * diff).sum())
                count += diff.numel()
        return (total / count) ** 0.5 if count else 0.0

    def _sync_warmup(self) -> None:
        for network in (self.model, self.target):
            if isinstance(network, AdaptiveResidualQNetwork) and network.gate is not None:
                network.gate_warmup = self.gradient_updates < self.gate_config.warmup_updates


def parameter_groups(model: QNetwork, dqn: DQNConfig) -> list[dict]:
    """Encoder / branch-core / gate / everything-else learning-rate groups.

    The branch-core group holds the circuit rotations and input scales for VQQN and the
    frequencies and phases for the Fourier control, so both "cores" get the same rate.
    Readout layers stay in the base group (v1.0 gave the quantum readout the higher rate).
    """
    branch = model.branch
    core_ids = {id(p) for p in branch.core_parameters()} if branch is not None else set()
    gate = getattr(model, "gate", None)
    gate_ids = {id(p) for p in gate.parameters()} if gate is not None else set()
    encoder_ids = {id(p) for p in model.encoder.parameters()}
    groups: dict[str, list] = {"base": [], "encoder": [], "core": [], "gate": []}
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        if id(parameter) in encoder_ids and dqn.encoder_learning_rate is not None:
            groups["encoder"].append(parameter)
        elif id(parameter) in core_ids and dqn.branch_learning_rate is not None:
            groups["core"].append(parameter)
        elif id(parameter) in gate_ids and dqn.gate_learning_rate is not None:
            groups["gate"].append(parameter)
        else:
            groups["base"].append(parameter)
    rates = {
        "base": dqn.learning_rate,
        "encoder": dqn.encoder_learning_rate,
        "core": dqn.branch_learning_rate,
        "gate": dqn.gate_learning_rate,
    }
    return [{"params": params, "lr": rates[name], "name": name} for name, params in groups.items() if params]
