from __future__ import annotations

import random
from statistics import mean


def bootstrap_mean_ci(
    values: list[float],
    *,
    samples: int = 5000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    if not values:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    estimates = []
    for _ in range(samples):
        draw = [rng.choice(values) for _ in values]
        estimates.append(mean(draw))
    estimates.sort()
    alpha = (1.0 - confidence) / 2.0
    low = estimates[int(alpha * (samples - 1))]
    high = estimates[int((1.0 - alpha) * (samples - 1))]
    return mean(values), low, high


def holm_correction(p_values: list[float]) -> list[float]:
    indexed = sorted(enumerate(p_values), key=lambda item: item[1])
    adjusted = [0.0] * len(p_values)
    running_max = 0.0
    total = len(p_values)
    for rank, (idx, p_value) in enumerate(indexed):
        corrected = min(1.0, (total - rank) * p_value)
        running_max = max(running_max, corrected)
        adjusted[idx] = running_max
    return adjusted


def paired_permutation_p_value(
    differences: list[float],
    *,
    samples: int = 10000,
    seed: int = 0,
) -> float:
    """Two-sided paired sign-flip permutation test for mean difference."""
    if not differences:
        return 1.0
    observed = abs(mean(differences))
    if observed == 0.0:
        return 1.0
    rng = random.Random(seed)
    extreme = 0
    draws = 0
    max_exact = 1 << len(differences)
    if len(differences) <= 16:
        for mask in range(max_exact):
            signed = [
                value if (mask >> idx) & 1 else -value
                for idx, value in enumerate(differences)
            ]
            extreme += abs(mean(signed)) >= observed
            draws += 1
    else:
        for _ in range(samples):
            signed = [
                value if rng.random() < 0.5 else -value
                for value in differences
            ]
            extreme += abs(mean(signed)) >= observed
            draws += 1
    return (extreme + 1.0) / (draws + 1.0)


def cliffs_delta(values_a: list[float], values_b: list[float]) -> float:
    """Cliff's delta effect size. Positive means values_a tends to be larger."""
    if not values_a or not values_b:
        return 0.0
    greater = 0
    less = 0
    for left in values_a:
        for right in values_b:
            if left > right:
                greater += 1
            elif left < right:
                less += 1
    return (greater - less) / (len(values_a) * len(values_b))
