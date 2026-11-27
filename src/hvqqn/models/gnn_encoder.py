from __future__ import annotations

import torch
from torch import nn


class GraphEncoder(nn.Module):
    """Small message-passing GNN implemented in pure PyTorch."""

    def __init__(self, node_dim: int, hidden_dim: int, layers: int):
        super().__init__()
        self.input = nn.Linear(node_dim, hidden_dim)
        self.self_layers = nn.ModuleList(
            nn.Linear(hidden_dim, hidden_dim) for _ in range(layers)
        )
        self.msg_layers = nn.ModuleList(
            nn.Linear(hidden_dim, hidden_dim) for _ in range(layers)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(hidden_dim) for _ in range(layers))

    def forward(self, node_features: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.input(node_features))
        for self_layer, msg_layer, norm in zip(
            self.self_layers, self.msg_layers, self.norms
        ):
            if edge_index.numel() == 0:
                aggregated = torch.zeros_like(h)
            else:
                src, dst = edge_index[0], edge_index[1]
                aggregated = torch.zeros_like(h)
                aggregated.index_add_(0, dst, h[src])
                degree = torch.zeros(h.shape[0], 1, device=h.device, dtype=h.dtype)
                degree.index_add_(0, dst, torch.ones_like(degree[dst]))
                aggregated = aggregated / degree.clamp_min(1.0)
            h = norm(torch.relu(self_layer(h) + msg_layer(aggregated)))
        return h
