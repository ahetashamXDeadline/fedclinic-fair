"""FedClinic-Fair: Lower-tail evaluation of personalized federated learning on MedMNIST."""

from src.config import (
    CONFIRMATION_SEEDS,
    DATASETS,
    DEV_SEED,
    METHODS,
    N_CLIENTS,
    PRIMARY_ALPHA,
)
from src.metrics import bottom_k_mean, brier_score, ece_score
from src.stats import bootstrap_ci, communication_payload_mib, holm_adjust

__all__ = [
    "CONFIRMATION_SEEDS",
    "DATASETS",
    "DEV_SEED",
    "METHODS",
    "N_CLIENTS",
    "PRIMARY_ALPHA",
    "bootstrap_ci",
    "bottom_k_mean",
    "brier_score",
    "communication_payload_mib",
    "ece_score",
    "holm_adjust",
]
