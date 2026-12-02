"""Study configuration, seeds, dataset constraints, and hyperparameter grids."""

from __future__ import annotations

DATASETS: tuple[str, ...] = ("pneumoniamnist", "breastmnist", "bloodmnist")

DEV_SEED: int = 42
N_CLIENTS: int = 5
PRIMARY_ALPHA: float = 0.3

GLOBAL_ROUNDS: int = 20
PERSONAL_ROUNDS: int = 10
LOCAL_EPOCHS: int = 1

IMAGE_SIZE: int = 96
FEATURE_DIM: int = 512
ADAPTER_DIM: int = 128
DROPOUT: float = 0.15

ADAPTER_LR: float = 1e-3
BASE_HEAD_LR: float = 1e-3
WEIGHT_DECAY: float = 1e-4
TRAIN_BATCH_SIZE: int = 64

BOTTOM_K: int = 2
ECE_BINS: int = 10

CONFIRMATION_SEEDS: dict[str, list[int]] = {
    "pneumoniamnist": [92, 102, 112, 122, 132, 142, 152, 162, 172, 182],
    "breastmnist": [92, 112, 132, 152, 172],
    "bloodmnist": [92, 112, 132, 152, 172],
}

HETEROGENEITY_SEEDS: tuple[int, ...] = (202, 212, 222)
REPRESENTATION_SEEDS: tuple[int, ...] = (302, 312, 322)

MIN_TRAIN_SAMPLES: dict[str, int] = {
    "pneumoniamnist": 40,
    "breastmnist": 25,
    "bloodmnist": 80,
}

METHODS: tuple[str, ...] = (
    "FedAvg",
    "FedProx",
    "q-FedAvg",
    "FedPer",
    "Head-FT",
    "WarmFedPer",
    "Ditto",
    "ProxHead",
)

TUNING_GRID: dict[str, list[float | int]] = {
    "FedProx_mu": [0.001, 0.01, 0.1],
    "qFedAvg_q": [0.5, 1.0, 5.0],
    "qFedAvg_lr": [0.01, 0.05],
    "HeadFT_lr": [5e-4, 1e-3, 2e-3],
    "HeadFT_epochs": [1, 3, 5],
    "Ditto_lambda": [0.01, 0.1, 1.0],
    "ProxHead_mu": [0.01, 0.1, 1.0],
    "ProxHead_lr": [5e-4, 1e-3, 2e-3],
}
