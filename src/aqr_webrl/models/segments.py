"""Per-state (segment) reductions over the flattened candidate-action dimension."""
from __future__ import annotations

import torch

from aqr_webrl.env.encoding import GraphBatch


def padded(values: torch.Tensor, batch: GraphBatch, fill: float) -> torch.Tensor:
    """Scatter per-action values into a (G, max_actions) matrix."""
    matrix = values.new_full((batch.num_graphs, max(1, batch.max_actions)), fill)
    matrix[batch.action_graph, batch.action_position] = values
    return matrix


def segment_max(values: torch.Tensor, batch: GraphBatch) -> torch.Tensor:
    return padded(values, batch, float("-inf")).max(dim=1).values


def segment_argmax(values: torch.Tensor, batch: GraphBatch) -> torch.Tensor:
    """Global row index of the best action in every state, shape (G,)."""
    local = padded(values, batch, float("-inf")).argmax(dim=1)
    return batch.action_offsets[:-1] + local


def segment_rank(values: torch.Tensor, batch: GraphBatch) -> torch.Tensor:
    """0-based descending rank of every action within its own state, shape (M,)."""
    matrix = padded(values, batch, float("-inf"))
    order = matrix.argsort(dim=1, descending=True)
    ranks = torch.empty_like(order)
    ranks.scatter_(1, order, torch.arange(order.shape[1], device=order.device).expand_as(order))
    return ranks[batch.action_graph, batch.action_position]
