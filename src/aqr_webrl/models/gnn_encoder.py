"""Shared state-action encoder: batched message-passing GNN plus feature assembly.

Every learned method (classical, Fourier, VQQN, residual, AQR) uses this encoder, so
critic comparisons isolate the critic head (plan section 4, fairness requirements).
The critic input for candidate a_i targeting DOM node v_i is
``[global pooled graph || node embedding h_i || instruction/fields || action features]``.
"""
from __future__ import annotations

import torch
from torch import nn

from aqr_webrl.env.encoding import (
    ACTION_FEATURE_DIM,
    AUX_FEATURE_DIM,
    NODE_FEATURE_DIM,
    GraphBatch,
)


class GraphEncoder(nn.Module):
    """Mean-aggregation message passing, identical in form to v1.0's encoder."""

    def __init__(self, node_dim: int, hidden_dim: int, layers: int):
        super().__init__()
        self.input = nn.Linear(node_dim, hidden_dim)
        self.self_layers = nn.ModuleList(nn.Linear(hidden_dim, hidden_dim) for _ in range(layers))
        self.msg_layers = nn.ModuleList(nn.Linear(hidden_dim, hidden_dim) for _ in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden_dim) for _ in range(layers))

    def forward(self, node_features: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.input(node_features))
        if edge_index.numel():
            src, dst = edge_index[0], edge_index[1]
            degree = torch.zeros(h.shape[0], 1, device=h.device, dtype=h.dtype)
            degree.index_add_(0, dst, torch.ones(dst.shape[0], 1, device=h.device, dtype=h.dtype))
            degree = degree.clamp_min(1.0)
        for self_layer, msg_layer, norm in zip(self.self_layers, self.msg_layers, self.norms):
            aggregated = torch.zeros_like(h)
            if edge_index.numel():
                aggregated.index_add_(0, dst, h[src])
                aggregated = aggregated / degree
            h = norm(torch.relu(self_layer(h) + msg_layer(aggregated)))
        return h


class StateActionEncoder(nn.Module):
    """Produces one feature row per candidate action in a GraphBatch."""

    def __init__(self, *, gnn_dim: int, gnn_layers: int, use_gnn: bool = True):
        super().__init__()
        self.use_gnn = use_gnn
        if use_gnn:
            self.gnn = GraphEncoder(NODE_FEATURE_DIM, gnn_dim, gnn_layers)
            node_dim = gnn_dim
        else:
            self.gnn = None
            node_dim = NODE_FEATURE_DIM
        self.output_dim = node_dim * 2 + AUX_FEATURE_DIM + ACTION_FEATURE_DIM

    def forward(self, batch: GraphBatch) -> torch.Tensor:
        if self.gnn is not None:
            nodes = self.gnn(batch.node_features, batch.edge_index)
        else:
            nodes = batch.node_features
        pooled = torch.zeros(batch.num_graphs, nodes.shape[1], device=nodes.device, dtype=nodes.dtype)
        pooled.index_add_(0, batch.node_graph, nodes)
        pooled = pooled / batch.nodes_per_graph.clamp_min(1).unsqueeze(1).to(nodes.dtype)
        return torch.cat(
            [
                pooled[batch.action_graph],
                nodes[batch.action_node],
                batch.aux_features[batch.action_graph],
                batch.action_features,
            ],
            dim=1,
        )
