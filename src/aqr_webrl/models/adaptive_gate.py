"""Adaptive quantum gate g(s, a) = sigmoid(f_G(h_{s,a})) (plan section 2.1).

The gate is action-conditioned and, by default, also sees the classical critic's value
and its margin to the best candidate in the same state (both detached), so it can learn
to spend quantum computation on close calls. Training uses the soft gate; inference
uses a hard decision ``g > tau`` that skips the circuit entirely for closed rows, with
tau calibrated from training-time gate values (never from test episodes).
"""
from __future__ import annotations

import torch
from torch import nn

from aqr_webrl.config import GateConfig


class AdaptiveGate(nn.Module):
    def __init__(self, input_dim: int, config: GateConfig):
        super().__init__()
        self.config = config
        extra = 2 if config.use_classical_margin else 0
        self.net = nn.Sequential(
            nn.Linear(input_dim + extra, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, 1),
        )
        nn.init.constant_(self.net[-1].bias, config.init_bias)

    def forward(
        self,
        features: torch.Tensor,
        classical_q: torch.Tensor,
        classical_margin: torch.Tensor,
    ) -> torch.Tensor:
        inputs = features.detach() if self.config.detach_features else features
        if self.config.use_classical_margin:
            inputs = torch.cat(
                [inputs, classical_q.detach().unsqueeze(1), classical_margin.detach().unsqueeze(1)],
                dim=1,
            )
        return torch.sigmoid(self.net(inputs).squeeze(-1))


def calibrated_threshold(samples: torch.Tensor | None, budget: float | None, default: float) -> float:
    """Threshold whose open rate on calibration samples equals ``budget``."""
    if budget is None or samples is None or samples.numel() == 0:
        return float(default)
    if budget >= 1.0:
        return -1.0  # open every row
    return float(torch.quantile(samples.float(), 1.0 - float(budget)))
