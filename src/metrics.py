"""Evaluation metrics, calibration error (ECE), and lower-tail aggregation."""

from __future__ import annotations

from typing import Iterable, Sequence

from src.config import BOTTOM_K, ECE_BINS


def bottom_k_mean(values: Iterable[float], k: int = BOTTOM_K) -> float:
    """Return the mean of the ``k`` lowest client scores (lower-tail summary)."""
    ordered = sorted(float(v) for v in values)
    if not ordered:
        raise ValueError("Cannot compute bottom-k mean over empty values.")
    take = min(k, len(ordered))
    return sum(ordered[:take]) / take


def ece_score(
    y_true: Sequence[int],
    probs: Sequence[Sequence[float]],
    bins: int = ECE_BINS,
) -> float:
    """Compute Expected Calibration Error (ECE) over uniform confidence bins."""
    if len(y_true) != len(probs):
        raise ValueError("y_true and probs must have equal length.")
    if not y_true:
        raise ValueError("Cannot compute ECE on empty predictions.")

    n = len(y_true)
    ece = 0.0
    for b in range(bins):
        lo = b / bins
        hi = (b + 1) / bins
        in_bin = []
        for idx, row in enumerate(probs):
            conf = max(row)
            pred = max(range(len(row)), key=row.__getitem__)
            matches_upper = conf <= hi if b == bins - 1 else conf < hi
            if lo <= conf and matches_upper:
                in_bin.append((1.0 if pred == y_true[idx] else 0.0, conf))
        if in_bin:
            acc = sum(acc_i for acc_i, _ in in_bin) / len(in_bin)
            avg_conf = sum(conf_i for _, conf_i in in_bin) / len(in_bin)
            ece += (len(in_bin) / n) * abs(acc - avg_conf)
    return float(ece)


def brier_score(y_true: Sequence[int], probs: Sequence[Sequence[float]], n_classes: int) -> float:
    """Compute multi-class Brier score."""
    if len(y_true) != len(probs) or not y_true:
        raise ValueError("y_true and probs must be non-empty and equal length.")

    total = 0.0
    for label, row in zip(y_true, probs):
        for c in range(n_classes):
            target = 1.0 if c == label else 0.0
            diff = row[c] - target
            total += diff * diff
    return total / len(y_true)


def selection_key(summary: dict[str, float]) -> tuple[float, float, float]:
    """Hierarchical validation selection key prioritizing lower-tail Macro-F1."""
    return (
        summary["bottom2_macro_f1"],
        summary["worst_macro_f1"],
        summary["mean_macro_f1"],
    )
