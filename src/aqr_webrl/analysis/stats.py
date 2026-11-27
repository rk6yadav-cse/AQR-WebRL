"""Statistics for paired, seed-level comparisons (plan section 6.1).

The independent training seed is the statistical unit: episodes improve the precision of
each seed's estimate but are never treated as independent replicates.
"""
from __future__ import annotations

import itertools

import numpy as np

EXACT_LIMIT = 16  # exact sign-flip enumeration up to 2**16 sign patterns


def bootstrap_ci(values, *, samples: int = 10000, confidence: float = 0.95, seed: int = 0):
    values = np.asarray(list(values), dtype=float)
    if values.size == 0:
        return float("nan"), float("nan"), float("nan")
    if values.size == 1:
        return float(values[0]), float(values[0]), float(values[0])
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(samples, values.size), replace=True).mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    return float(values.mean()), float(np.quantile(draws, alpha)), float(np.quantile(draws, 1 - alpha))


def hierarchical_bootstrap_ci(per_seed_outcomes, *, samples: int = 5000, confidence: float = 0.95, seed: int = 0):
    """Resample seeds, then episodes within each seed (supplementary analysis)."""
    groups = [np.asarray(group, dtype=float) for group in per_seed_outcomes if len(group)]
    if not groups:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    point = float(np.mean([group.mean() for group in groups]))
    estimates = np.empty(samples)
    for draw in range(samples):
        chosen = rng.integers(0, len(groups), size=len(groups))
        estimates[draw] = np.mean([rng.choice(groups[i], size=groups[i].size).mean() for i in chosen])
    alpha = (1.0 - confidence) / 2.0
    return point, float(np.quantile(estimates, alpha)), float(np.quantile(estimates, 1 - alpha))


def sign_flip_p_value(differences, *, alternative: str = "two-sided", samples: int = 200000, seed: int = 0) -> float:
    """Paired sign-flip permutation test on the mean difference.

    Exact enumeration for n <= 16 (p = extreme / 2**n, no +1 correction because the
    full permutation distribution is used); Monte Carlo with the +1 correction beyond.
    """
    diffs = np.asarray(list(differences), dtype=float)
    n = diffs.size
    if n == 0 or np.allclose(diffs, 0.0):
        return 1.0
    observed = diffs.mean()
    if n <= EXACT_LIMIT:
        signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
        means = (signs * diffs).mean(axis=1)
        return float(_extreme(means, observed, alternative).mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice((1.0, -1.0), size=(samples, n))
    means = (signs * diffs).mean(axis=1)
    return float((_extreme(means, observed, alternative).sum() + 1) / (samples + 1))


def minimum_attainable_p(n: int, alternative: str = "two-sided") -> float:
    """Smallest p-value the exact sign-flip test can produce with n paired seeds."""
    if n <= 0:
        return 1.0
    return (2.0 if alternative == "two-sided" else 1.0) / 2.0**n


def _extreme(means: np.ndarray, observed: float, alternative: str) -> np.ndarray:
    tolerance = 1e-12
    if alternative == "greater":
        return means >= observed - tolerance
    if alternative == "less":
        return means <= observed + tolerance
    return np.abs(means) >= abs(observed) - tolerance


def holm(p_values) -> list[float]:
    p_values = list(p_values)
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [1.0] * len(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def cliffs_delta(a, b) -> float:
    a = np.asarray(list(a), dtype=float)
    b = np.asarray(list(b), dtype=float)
    if a.size == 0 or b.size == 0:
        return float("nan")
    greater = (a[:, None] > b[None, :]).sum()
    less = (a[:, None] < b[None, :]).sum()
    return float((greater - less) / (a.size * b.size))
