"""Paired statistical inference and communication payload accounting."""

from __future__ import annotations

import random
from typing import Sequence

from src.config import N_CLIENTS


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down family-wise error adjustment."""
    m = len(p_values)
    if m == 0:
        return []

    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    adjusted = [0.0] * m
    running = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        running = max(running, (m - rank) * float(p_val))
        adjusted[orig_idx] = min(running, 1.0)
    return adjusted


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 10000,
    seed: int = 12345,
) -> tuple[float, float]:
    """Compute a 95% percentile bootstrap confidence interval for the sample mean."""
    if not values:
        raise ValueError("Cannot bootstrap an empty sequence.")

    vals = [float(v) for v in values]
    n = len(vals)
    rng = random.Random(seed)
    means = sorted(
        sum(vals[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(n_resamples)
    )
    lo_idx = int(0.025 * (n_resamples - 1))
    hi_idx = int(0.975 * (n_resamples - 1))
    return means[lo_idx], means[hi_idx]


def communication_payload_mib(
    shared_params: int,
    rounds: int,
    n_clients: int = N_CLIENTS,
    bytes_per_param: int = 4,
) -> float:
    """Compute two-way parameter communication payload in MiB (upload + download)."""
    total_bytes = shared_params * bytes_per_param * n_clients * rounds * 2
    return total_bytes / (1024 ** 2)
