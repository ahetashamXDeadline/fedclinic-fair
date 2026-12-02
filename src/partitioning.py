"""Dirichlet class-conditional partitioning and split integrity validation."""

from __future__ import annotations

from typing import Any


def validate_partition(parts: dict[int, list[int]], total_samples: int) -> None:
    """Verify that client partitions are disjoint and cover ``0..total_samples-1``."""
    all_ids = [idx for indices in parts.values() for idx in indices]
    if len(all_ids) != total_samples:
        raise ValueError(f"Expected {total_samples} assigned samples, found {len(all_ids)}.")
    if len(set(all_ids)) != total_samples or set(all_ids) != set(range(total_samples)):
        raise ValueError("Client partitions must form an exact cover without duplicates.")


def sample_class_profiles(n_classes: int, n_clients: int, alpha: float, rng: Any) -> Any:
    """Draw one Dirichlet(alpha) allocation profile per class across clients."""
    import numpy as np

    return np.vstack([rng.dirichlet(np.full(n_clients, alpha)) for _ in range(n_classes)])


def allocate_by_profile(
    labels: Any,
    profiles: Any,
    rng: Any,
    min_per_class: int = 0,
) -> dict[int, list[int]]:
    """Allocate sample indices to clients using class-conditional multinomial draws."""
    import numpy as np

    n_classes, n_clients = profiles.shape
    parts: dict[int, list[int]] = {k: [] for k in range(n_clients)}

    for cls_idx in range(n_classes):
        ids = np.flatnonzero(labels == cls_idx).copy()
        rng.shuffle(ids)
        mandatory = n_clients * min_per_class
        if len(ids) < mandatory:
            raise ValueError(
                f"Class {cls_idx} has {len(ids)} samples, fewer than mandatory {mandatory}."
            )

        cursor = 0
        for client_id in range(n_clients):
            if min_per_class > 0:
                parts[client_id].extend(ids[cursor : cursor + min_per_class].astype(int).tolist())
                cursor += min_per_class

        remaining = ids[cursor:]
        counts = rng.multinomial(len(remaining), profiles[cls_idx])
        rem_cursor = 0
        for client_id, count in enumerate(counts):
            parts[client_id].extend(
                remaining[rem_cursor : rem_cursor + count].astype(int).tolist()
            )
            rem_cursor += count

    for client_id in parts:
        rng.shuffle(parts[client_id])
    return parts
