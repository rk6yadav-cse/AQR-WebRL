from __future__ import annotations

import copy
import random
from typing import Any

import torch
from torch import nn

from hvqqn.agents.replay_buffer import ReplayBuffer, Transition
from hvqqn.env.candidate_actions import CandidateAction, generate_candidates
from hvqqn.env.encoding import encode_state


class DQNAgent:
    def __init__(
        self,
        policy: nn.Module,
        *,
        gamma: float,
        learning_rate: float,
        batch_size: int,
        learning_starts: int,
        grad_clip_norm: float,
        device: torch.device,
        encoder_learning_rate: float | None = None,
        quantum_learning_rate: float | None = None,
        success_replay_fraction: float = 0.0,
        priority_alpha: float = 0.0,
    ):
        self.policy = policy.to(device)
        self.target = copy.deepcopy(policy).to(device)
        self.target.load_state_dict(self.policy.state_dict())
        self.target.eval()
        self.gamma = gamma
        self.batch_size = batch_size
        self.learning_starts = learning_starts
        self.grad_clip_norm = grad_clip_norm
        self.success_replay_fraction = success_replay_fraction
        self.priority_alpha = priority_alpha
        self.device = device
        self.optimizer = torch.optim.Adam(
            _parameter_groups(
                self.policy,
                learning_rate=learning_rate,
                encoder_learning_rate=encoder_learning_rate,
                quantum_learning_rate=quantum_learning_rate,
            )
        )
        self.loss_fn = nn.SmoothL1Loss(reduction="none")
        self.gradient_updates = 0

    def select_action(
        self,
        observation: dict[str, Any],
        *,
        epsilon: float,
        rng: random.Random,
    ) -> tuple[CandidateAction | None, list[CandidateAction]]:
        candidates = generate_candidates(observation)
        if not candidates:
            return None, candidates
        if rng.random() < epsilon:
            return rng.choice(candidates), candidates
        with torch.no_grad():
            encoded = encode_state(observation, candidates, device=self.device)
            q_values = self.policy(encoded)
            return candidates[int(torch.argmax(q_values).item())], candidates

    def optimize(self, replay: ReplayBuffer, rng: random.Random) -> dict[str, float] | None:
        if len(replay) < max(self.learning_starts, self.batch_size):
            return None
        sample_indices, transitions = replay.sample_with_indices(
            self.batch_size,
            rng,
            success_fraction=self.success_replay_fraction,
            priority_alpha=self.priority_alpha,
        )
        predictions = []
        targets = []
        used_indices = []
        for sample_index, transition in zip(sample_indices, transitions):
            candidates = generate_candidates(transition.observation)
            action_index = _find_action_index(candidates, transition.action)
            if action_index is None:
                continue
            used_indices.append(sample_index)
            encoded = encode_state(transition.observation, candidates, device=self.device)
            q_values = self.policy(encoded)
            predictions.append(q_values[action_index])

            with torch.no_grad():
                target_value = torch.tensor(
                    transition.reward,
                    dtype=torch.float32,
                    device=self.device,
                )
                if not transition.done:
                    next_candidates = generate_candidates(transition.next_observation)
                    if next_candidates:
                        next_encoded = encode_state(
                            transition.next_observation,
                            next_candidates,
                            device=self.device,
                        )
                        online_next_q = self.policy(next_encoded)
                        next_action_index = int(torch.argmax(online_next_q).item())
                        target_next_q = self.target(next_encoded)[next_action_index]
                        target_value = (
                            target_value
                            + float(transition.bootstrap_discount) * target_next_q
                        )
                targets.append(target_value)

        if not predictions:
            return None
        prediction_tensor = torch.stack(predictions)
        target_tensor = torch.stack(targets)
        per_sample_loss = self.loss_fn(prediction_tensor, target_tensor)
        loss = per_sample_loss.mean()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = _gradient_norm(self.policy)
        if self.grad_clip_norm > 0:
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.grad_clip_norm)
        target_difference = _target_network_difference(self.policy, self.target)
        self.optimizer.step()
        self.gradient_updates += 1
        q_values = prediction_tensor.detach()
        td_errors = (target_tensor.detach() - prediction_tensor.detach()).abs()
        replay.update_priorities(
            used_indices,
            [float(value.cpu().item()) + 1e-6 for value in td_errors],
        )
        return {
            "td_loss": float(loss.detach().cpu().item()),
            "mean_abs_td_error": float(td_errors.mean().cpu().item()),
            "mean_q_value": float(q_values.mean().cpu().item()),
            "max_q_value": float(q_values.max().cpu().item()),
            "std_q_value": float(q_values.std(unbiased=False).cpu().item()),
            "gradient_norm": gradient_norm,
            "target_network_difference": target_difference,
            "gradient_update": float(self.gradient_updates),
        }

    def update_target(self) -> None:
        self.target.load_state_dict(self.policy.state_dict())


def _find_action_index(
    candidates: list[CandidateAction], action: CandidateAction
) -> int | None:
    key = _action_key(action)
    for idx, candidate in enumerate(candidates):
        if _action_key(candidate) == key:
            return idx
    return None


def _action_key(action: CandidateAction) -> tuple[str, int, int | None]:
    return (action.action_type.value, action.ref, action.field_index)


def _gradient_norm(model: nn.Module) -> float:
    total = 0.0
    for parameter in model.parameters():
        if parameter.grad is not None:
            value = parameter.grad.detach().data.norm(2).item()
            total += value * value
    return total**0.5


def _target_network_difference(policy: nn.Module, target: nn.Module) -> float:
    total = 0.0
    count = 0
    with torch.no_grad():
        for policy_param, target_param in zip(policy.parameters(), target.parameters()):
            diff = (policy_param.detach() - target_param.detach()).float()
            total += float((diff * diff).sum().cpu().item())
            count += diff.numel()
    if count == 0:
        return 0.0
    return (total / count) ** 0.5


def _parameter_groups(
    model: nn.Module,
    *,
    learning_rate: float,
    encoder_learning_rate: float | None,
    quantum_learning_rate: float | None,
) -> list[dict[str, object]]:
    encoder_params = []
    quantum_params = []
    base_params = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("encoder.") and encoder_learning_rate is not None:
            encoder_params.append(parameter)
        elif (
            quantum_learning_rate is not None
            and (
                "q_weights" in name
                or "input_scales" in name
                or ".readout." in name
                or name.endswith("readout.weight")
                or name.endswith("readout.bias")
            )
        ):
            quantum_params.append(parameter)
        else:
            base_params.append(parameter)
    groups: list[dict[str, object]] = []
    if base_params:
        groups.append({"params": base_params, "lr": learning_rate})
    if encoder_params:
        groups.append({"params": encoder_params, "lr": encoder_learning_rate})
    if quantum_params:
        groups.append({"params": quantum_params, "lr": quantum_learning_rate})
    return groups
