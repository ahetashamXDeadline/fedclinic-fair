"""Federated optimization routines for global, fairness-aware, and personalized FL."""

from __future__ import annotations

from typing import Any

from src.config import ADAPTER_LR, BASE_HEAD_LR, LOCAL_EPOCHS, WEIGHT_DECAY


def train_local_adamw(
    model: Any,
    loader: Any,
    class_weights: Any,
    device: Any,
    epochs: int = LOCAL_EPOCHS,
    adapter_lr: float = ADAPTER_LR,
    head_lr: float = BASE_HEAD_LR,
    freeze_adapter: bool = False,
    prox_ref: dict[str, Any] | None = None,
    prox_mu: float = 0.0,
    prox_prefixes: tuple[str, ...] | None = None,
) -> float:
    """Run local client AdamW updates with optional tensor-normalized proximal anchoring."""
    import torch
    import torch.nn as nn

    model = model.to(device).train()
    for param in model.adapter.parameters():
        param.requires_grad = not freeze_adapter

    param_groups = []
    if not freeze_adapter:
        param_groups.append({"params": model.adapter.parameters(), "lr": adapter_lr})
    param_groups.append({"params": model.head.parameters(), "lr": head_lr})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    ref = {k: v.to(device) for k, v in prox_ref.items()} if prox_ref is not None else None

    loss_sum = 0.0
    sample_count = 0
    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            ce_loss = criterion(model(x), y)
            prox_loss = torch.tensor(0.0, device=device)
            if ref is not None and prox_mu > 0.0:
                for name, param in model.named_parameters():
                    matches = prox_prefixes is None or any(
                        name.startswith(prefix) for prefix in prox_prefixes
                    )
                    if matches and name in ref:
                        prox_loss = prox_loss + (param - ref[name]).pow(2).mean()
            total_loss = ce_loss + 0.5 * prox_mu * prox_loss
            total_loss.backward()
            optimizer.step()
            loss_sum += float(total_loss.item()) * len(y)
            sample_count += len(y)

    return loss_sum / max(sample_count, 1)


def qfedavg_server_update(
    server: dict[str, Any],
    local_states: list[dict[str, Any]],
    local_losses: list[float],
    counts: list[int],
    q: float,
    local_lr: float,
) -> dict[str, Any]:
    """Apply full-participation q-FedAvg server aggregation weighted by client loss."""
    import torch

    keys = list(server)
    floating_keys = [k for k in keys if torch.is_floating_point(server[k])]
    total_n = float(sum(counts))
    numer = {k: torch.zeros_like(server[k], dtype=torch.float32) for k in floating_keys}
    denom = 0.0
    eps = 1e-10

    for state, loss_value, n_k in zip(local_states, local_losses, counts):
        p_k = float(n_k) / total_n
        f = max(float(loss_value), eps)
        f_q = f ** q
        f_qm1 = f ** (q - 1.0)

        grad_norm_sq = 0.0
        for key in floating_keys:
            grad = (server[key].float() - state[key].float()) / float(local_lr)
            grad_norm_sq += float(torch.sum(grad * grad).item())
            numer[key] += p_k * f_q * grad

        denom += p_k * (q * f_qm1 * grad_norm_sq + (1.0 / float(local_lr)) * f_q)

    if denom <= 0.0:
        raise FloatingPointError(f"Invalid q-FedAvg denominator: {denom}")

    updated: dict[str, Any] = {}
    for key in keys:
        if key in numer:
            tensor = server[key].float() - numer[key] / denom
            updated[key] = tensor.to(server[key].dtype)
        else:
            updated[key] = server[key].clone()
    return updated
