"""Classical critic heads: tuned MLP (B1) and capacity-matched MLP (B2)."""
from __future__ import annotations

from torch import nn


class ClassicalCritic(nn.Module):
    """B1: two hidden layers, optional LayerNorm (a tuned hyperparameter)."""

    def __init__(self, input_dim: int, hidden_dim: int, norm: str = "none"):
        super().__init__()
        if norm not in {"none", "layernorm"}:
            raise ValueError(f"Unknown head_norm '{norm}'")
        layers: list[nn.Module] = [nn.Linear(input_dim, hidden_dim)]
        if norm == "layernorm":
            layers.append(nn.LayerNorm(hidden_dim))
        layers += [nn.ReLU(), nn.Linear(hidden_dim, hidden_dim)]
        if norm == "layernorm":
            layers.append(nn.LayerNorm(hidden_dim))
        layers += [nn.ReLU(), nn.Linear(hidden_dim, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, features):
        return self.net(features).squeeze(-1)


class MatchedCritic(nn.Module):
    """B2: Linear -> LayerNorm -> GELU -> Linear, sized to a target parameter count.

    It shares the VQQN projection's normalisation and activation, so a gap between
    B2 and VQQN cannot be explained by LayerNorm/GELU alone.
    """

    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features):
        return self.net(features).squeeze(-1)


def matched_parameter_count(input_dim: int, hidden_dim: int) -> int:
    return hidden_dim * (input_dim + 4) + 1


def matched_hidden_dim(input_dim: int, target_parameters: int) -> int:
    """Hidden width whose MatchedCritic parameter count is closest to the target."""
    estimate = max(1, round((target_parameters - 1) / (input_dim + 4)))
    candidates = [max(1, estimate - 1), estimate, estimate + 1]
    return min(candidates, key=lambda h: abs(matched_parameter_count(input_dim, h) - target_parameters))
