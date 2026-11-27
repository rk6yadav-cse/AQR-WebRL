from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from hvqqn.config import ModelConfig
from hvqqn.env.encoding import (
    ACTION_FEATURE_DIM,
    AUX_FEATURE_DIM,
    NODE_FEATURE_DIM,
    EncodedState,
)
from hvqqn.models.gnn_encoder import GraphEncoder
from hvqqn.models.vqqn_critic import VQQNHead


class MLPDQN(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        hidden = config.hidden_dim
        in_dim = NODE_FEATURE_DIM * 2 + AUX_FEATURE_DIM + ACTION_FEATURE_DIM
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, encoded: EncodedState) -> torch.Tensor:
        if encoded.action_features.shape[0] == 0:
            return torch.empty(0, device=encoded.node_features.device)
        global_state = encoded.node_features.mean(dim=0)
        node_state = _action_node_features(encoded, encoded.node_features)
        state = _state_action_features(global_state, node_state, encoded)
        return self.net(state).squeeze(-1)


class GNNDQN(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        hidden = config.hidden_dim
        self.encoder = GraphEncoder(NODE_FEATURE_DIM, config.gnn_dim, config.gnn_layers)
        in_dim = config.gnn_dim * 2 + AUX_FEATURE_DIM + ACTION_FEATURE_DIM
        self.head = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, encoded: EncodedState) -> torch.Tensor:
        if encoded.action_features.shape[0] == 0:
            return torch.empty(0, device=encoded.node_features.device)
        node_embeddings = self.encoder(encoded.node_features, encoded.edge_index)
        global_state = node_embeddings.mean(dim=0)
        node_state = _action_node_features(encoded, node_embeddings)
        state = _state_action_features(global_state, node_state, encoded)
        return self.head(state).squeeze(-1)


class MatchedGNNDQN(nn.Module):
    """GNN-DQN with a deliberately small MLP critic for VQQN capacity control."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.encoder = GraphEncoder(NODE_FEATURE_DIM, config.gnn_dim, config.gnn_layers)
        in_dim = config.gnn_dim * 2 + AUX_FEATURE_DIM + ACTION_FEATURE_DIM
        hidden = config.matched_hidden_dim
        self.head = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, encoded: EncodedState) -> torch.Tensor:
        if encoded.action_features.shape[0] == 0:
            return torch.empty(0, device=encoded.node_features.device)
        node_embeddings = self.encoder(encoded.node_features, encoded.edge_index)
        global_state = node_embeddings.mean(dim=0)
        node_state = _action_node_features(encoded, node_embeddings)
        state = _state_action_features(global_state, node_state, encoded)
        return self.head(state).squeeze(-1)


class VQQNDQN(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.encoder = GraphEncoder(NODE_FEATURE_DIM, config.gnn_dim, config.gnn_layers)
        self.head = VQQNHead(
            input_dim=config.gnn_dim * 2 + AUX_FEATURE_DIM + ACTION_FEATURE_DIM,
            qubits=config.vqqn_qubits,
            layers=config.vqqn_layers,
            shots=config.vqqn_shots,
            noise=config.vqqn_noise,
            entanglement=config.vqqn_entanglement,
            data_reuploading=config.vqqn_data_reuploading,
        )

    def forward(self, encoded: EncodedState) -> torch.Tensor:
        if encoded.action_features.shape[0] == 0:
            return torch.empty(0, device=encoded.node_features.device)
        output_device = encoded.node_features.device
        node_embeddings = self.encoder(encoded.node_features, encoded.edge_index)
        global_state = node_embeddings.mean(dim=0)
        node_state = _action_node_features(encoded, node_embeddings)
        state_action = _state_action_features(global_state, node_state, encoded)
        return self.head(state_action.cpu()).to(output_device)


class ResidualVQQNDQN(nn.Module):
    """Hybrid critic: classical GNN action scorer plus a small VQQN residual."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        hidden = config.hidden_dim
        input_dim = config.gnn_dim * 2 + AUX_FEATURE_DIM + ACTION_FEATURE_DIM
        self.encoder = GraphEncoder(NODE_FEATURE_DIM, config.gnn_dim, config.gnn_layers)
        self.classical_head = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.quantum_head = VQQNHead(
            input_dim=input_dim,
            qubits=config.vqqn_qubits,
            layers=config.vqqn_layers,
            shots=config.vqqn_shots,
            noise=config.vqqn_noise,
            entanglement=config.vqqn_entanglement,
            data_reuploading=config.vqqn_data_reuploading,
        )
        self.quantum_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, encoded: EncodedState) -> torch.Tensor:
        if encoded.action_features.shape[0] == 0:
            return torch.empty(0, device=encoded.node_features.device)
        output_device = encoded.node_features.device
        node_embeddings = self.encoder(encoded.node_features, encoded.edge_index)
        global_state = node_embeddings.mean(dim=0)
        node_state = _action_node_features(encoded, node_embeddings)
        state_action = _state_action_features(global_state, node_state, encoded)
        classical_q = self.classical_head(state_action).squeeze(-1)
        quantum_q = self.quantum_head(state_action.cpu()).to(output_device)
        return classical_q + self.quantum_scale.to(output_device) * quantum_q


def build_q_network(method: str, config: ModelConfig) -> nn.Module:
    normalized = method.lower().replace("-", "_")
    if normalized in {"mlp", "mlp_dqn"}:
        return MLPDQN(config)
    if normalized in {"gnn", "gnn_dqn"}:
        return GNNDQN(config)
    if normalized in {
        "gnn_matched",
        "gnn_matched_dqn",
        "parameter_matched_gnn_dqn",
    }:
        return MatchedGNNDQN(config)
    if normalized in {"vqqn", "vqqn_dqn", "gnn_vqqn_dqn"}:
        return VQQNDQN(config)
    if normalized in {"residual_vqqn", "residual_vqqn_dqn", "hybrid_vqqn_dqn"}:
        return ResidualVQQNDQN(config)
    raise ValueError(f"Unknown DQN method: {method}")


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def model_cost_breakdown(model: nn.Module) -> dict[str, int | float | None]:
    total = count_parameters(model)
    encoder_parameters = 0
    critic_parameters = total
    if hasattr(model, "encoder"):
        encoder_parameters = count_parameters(model.encoder)
        critic_parameters = total - encoder_parameters
    vqqn_head = find_vqqn_head(model)
    if vqqn_head is None:
        return {
            "encoder_parameters": encoder_parameters,
            "critic_parameters": critic_parameters,
            "total_parameters": total,
            "qubits": None,
            "circuit_layers": None,
            "circuit_depth": None,
            "rotation_gate_count": None,
            "cnot_gate_count": None,
            "measurement_count": None,
            "shot_count": None,
            "quantum_device": None,
            "diff_method": None,
            "entanglement": None,
            "data_reuploading": None,
            "circuit_calls": None,
        }
    snapshot = vqqn_head.quantum_metric_snapshot()
    return {
        "encoder_parameters": encoder_parameters,
        "critic_parameters": critic_parameters,
        "total_parameters": total,
        "qubits": snapshot["qubits"],
        "circuit_layers": snapshot["circuit_layers"],
        "circuit_depth": snapshot["circuit_depth"],
        "rotation_gate_count": snapshot["rotation_gate_count"],
        "cnot_gate_count": snapshot["cnot_gate_count"],
        "measurement_count": snapshot["measurement_count"],
        "shot_count": snapshot["shot_count"],
        "quantum_device": snapshot["quantum_device"],
        "diff_method": snapshot["diff_method"],
        "entanglement": snapshot["entanglement"],
        "data_reuploading": snapshot["data_reuploading"],
        "circuit_calls": snapshot["circuit_calls"],
    }


def find_vqqn_head(model: nn.Module) -> VQQNHead | None:
    for module in model.modules():
        if isinstance(module, VQQNHead):
            return module
    return None


def model_config_to_dict(config: ModelConfig) -> dict[str, Any]:
    return {
        "hidden_dim": config.hidden_dim,
        "matched_hidden_dim": config.matched_hidden_dim,
        "gnn_layers": config.gnn_layers,
        "gnn_dim": config.gnn_dim,
        "vqqn_qubits": config.vqqn_qubits,
        "vqqn_layers": config.vqqn_layers,
        "vqqn_shots": config.vqqn_shots,
        "vqqn_noise": config.vqqn_noise,
        "vqqn_entanglement": config.vqqn_entanglement,
        "vqqn_data_reuploading": config.vqqn_data_reuploading,
    }


def _action_node_features(
    encoded: EncodedState,
    node_features: torch.Tensor,
) -> torch.Tensor:
    if node_features.shape[0] == 0:
        return torch.zeros(
            encoded.action_features.shape[0],
            node_features.shape[1],
            device=encoded.action_features.device,
            dtype=encoded.action_features.dtype,
        )
    indices = encoded.action_node_indices.clamp(0, node_features.shape[0] - 1)
    return node_features[indices]


def _state_action_features(
    global_state: torch.Tensor,
    node_state: torch.Tensor,
    encoded: EncodedState,
) -> torch.Tensor:
    action_count = encoded.action_features.shape[0]
    global_repeated = global_state.unsqueeze(0).expand(action_count, -1)
    aux_repeated = encoded.aux_features.unsqueeze(0).expand(action_count, -1)
    return torch.cat(
        [global_repeated, node_state, aux_repeated, encoded.action_features],
        dim=1,
    )
