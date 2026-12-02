"""Trainable adapter/head architecture and federated state aggregation helpers."""

from __future__ import annotations

from typing import Any

from src.config import ADAPTER_DIM, DROPOUT, FEATURE_DIM


def build_feature_classifier(
    n_classes: int,
    input_dim: int = FEATURE_DIM,
    adapter_dim: int = ADAPTER_DIM,
    dropout: float = DROPOUT,
) -> Any:
    """Build the two-part classifier (shared LayerNorm-ReLU adapter + linear head)."""
    import torch.nn as nn

    class FeatureClassifier(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.adapter = nn.Sequential(
                nn.Linear(input_dim, adapter_dim),
                nn.LayerNorm(adapter_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            self.head = nn.Linear(adapter_dim, n_classes)

        def forward(self, x: Any) -> Any:
            return self.head(self.adapter(x))

    return FeatureClassifier()


def cpu_state(model: Any) -> dict[str, Any]:
    """Detach and clone a model state dict onto CPU."""
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def subset_state(state: dict[str, Any], prefix: str) -> dict[str, Any]:
    """Extract parameter tensors matching a module prefix such as ``'adapter.'``."""
    return {k: v.clone() for k, v in state.items() if k.startswith(prefix)}


def compose_state(
    template: dict[str, Any],
    shared: dict[str, Any],
    personal: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge shared adapter weights and optional client-specific head weights."""
    merged = {k: v.clone() for k, v in template.items()}
    merged.update({k: v.clone() for k, v in shared.items()})
    if personal is not None:
        merged.update({k: v.clone() for k, v in personal.items()})
    return merged


def weighted_average(
    states: list[dict[str, Any]],
    counts: list[int],
    keys: list[str],
) -> dict[str, Any]:
    """Compute sample-weighted FedAvg parameter aggregation over floating tensors."""
    import torch

    total = float(sum(counts))
    if total <= 0:
        raise ValueError("Total client sample count must be positive.")

    out: dict[str, Any] = {}
    max_idx = max(range(len(counts)), key=counts.__getitem__)
    for key in keys:
        tensors = [state[key] for state in states]
        if torch.is_floating_point(tensors[0]):
            accum = sum(t.float() * (n / total) for t, n in zip(tensors, counts))
            out[key] = accum.to(tensors[0].dtype)
        else:
            out[key] = tensors[max_idx].clone()
    return out
