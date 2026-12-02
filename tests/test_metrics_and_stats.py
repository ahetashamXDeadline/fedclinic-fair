"""Tests for lower-tail metrics, calibration, statistics, and communication accounting."""

from __future__ import annotations

import unittest

from src.config import ADAPTER_DIM, FEATURE_DIM, GLOBAL_ROUNDS, PERSONAL_ROUNDS
from src.metrics import bottom_k_mean, brier_score, ece_score, selection_key
from src.partitioning import validate_partition
from src.stats import bootstrap_ci, communication_payload_mib, holm_adjust


class MetricsAndStatsTests(unittest.TestCase):
    def test_bottom_k_mean_selects_weakest_clients(self) -> None:
        scores = [0.90, 0.40, 0.85, 0.30, 0.70]
        self.assertAlmostEqual(bottom_k_mean(scores, k=2), 0.35)

    def test_ece_score_zero_for_perfectly_calibrated_predictions(self) -> None:
        y_true = [0, 1]
        probs = [[1.0, 0.0], [0.0, 1.0]]
        self.assertAlmostEqual(ece_score(y_true, probs, bins=10), 0.0)
        self.assertAlmostEqual(brier_score(y_true, probs, n_classes=2), 0.0)

    def test_holm_adjust_matches_paper_table_iii(self) -> None:
        # Raw Wilcoxon p-values from Table III: Pneumonia=0.0039, Breast=1.0, Blood=0.0625
        adjusted = holm_adjust([0.0039, 1.0, 0.0625])
        self.assertAlmostEqual(adjusted[0], 0.0117, places=4)
        self.assertAlmostEqual(adjusted[1], 1.0000, places=4)
        self.assertAlmostEqual(adjusted[2], 0.1250, places=4)

    def test_bootstrap_ci_bounds_ordered(self) -> None:
        lo, hi = bootstrap_ci([0.05, 0.08, 0.09, 0.11, 0.07], n_resamples=1000, seed=42)
        self.assertLess(lo, hi)
        self.assertGreater(lo, 0.0)

    def test_validate_partition_checks_exact_cover(self) -> None:
        validate_partition({0: [0, 2], 1: [1, 3, 4]}, total_samples=5)
        with self.assertRaises(ValueError):
            validate_partition({0: [0, 1], 1: [1, 2]}, total_samples=4)

    def test_communication_payload_matches_paper_numbers(self) -> None:
        # Binary classifier: adapter = 512*128 + 128 + 128*2 (LayerNorm weight+bias) = 65920
        adapter_params = FEATURE_DIM * ADAPTER_DIM + ADAPTER_DIM + 2 * ADAPTER_DIM
        head_params = ADAPTER_DIM * 2 + 2
        total_params = adapter_params + head_params
        self.assertEqual(adapter_params, 65920)
        self.assertEqual(head_params, 258)

        fedavg_mib = communication_payload_mib(total_params, GLOBAL_ROUNDS)
        fedper_mib = communication_payload_mib(adapter_params, GLOBAL_ROUNDS)
        warm_mib = fedavg_mib + communication_payload_mib(adapter_params, PERSONAL_ROUNDS)

        self.assertAlmostEqual(fedavg_mib, 50.490, places=2)
        self.assertAlmostEqual(fedper_mib, 50.293, places=2)
        self.assertAlmostEqual(warm_mib, 75.636, places=2)

    def test_selection_key_prioritizes_bottom2(self) -> None:
        a = {"bottom2_macro_f1": 0.58, "worst_macro_f1": 0.45, "mean_macro_f1": 0.65}
        b = {"bottom2_macro_f1": 0.56, "worst_macro_f1": 0.50, "mean_macro_f1": 0.72}
        self.assertGreater(selection_key(a), selection_key(b))


if __name__ == "__main__":
    unittest.main()
