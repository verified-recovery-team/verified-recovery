"""Tests for the GRU-GNN grouped training/evaluation runner."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SCRIPT_PATH = REPO_ROOT / "ai/scripts/training/train_gru_gnn.py"
SPEC = importlib.util.spec_from_file_location("train_gru_gnn", SCRIPT_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Cannot import training runner from {SCRIPT_PATH}")
trainer = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = trainer
SPEC.loader.exec_module(trainer)

from ai.models.gru_gnn import DEFAULT_NODE_ORDER  # noqa: E402


def make_adjacency() -> np.ndarray:
    node = {name: index for index, name in enumerate(DEFAULT_NODE_ORDER)}
    edges = (
        ("frontend", "adservice"),
        ("frontend", "cartservice"),
        ("frontend", "checkoutservice"),
        ("frontend", "currencyservice"),
        ("frontend", "productcatalogservice"),
        ("frontend", "recommendationservice"),
        ("frontend", "shippingservice"),
        ("checkoutservice", "cartservice"),
        ("checkoutservice", "currencyservice"),
        ("checkoutservice", "emailservice"),
        ("checkoutservice", "paymentservice"),
        ("checkoutservice", "productcatalogservice"),
        ("checkoutservice", "shippingservice"),
        ("recommendationservice", "productcatalogservice"),
        ("cartservice", "redis-cart"),
    )
    adjacency = np.zeros((11, 11), dtype=np.float32)
    for source, target in edges:
        adjacency[node[source], node[target]] = 1.0
    return adjacency


class TrainingRunnerTests(unittest.TestCase):
    def test_inner_preprocessing_fits_statistics_on_training_only(self) -> None:
        # Two nodes, two features, three time steps. Validation values are
        # deliberately far from training values to expose leakage.
        raw = np.empty((4, 3, 2, 2), dtype=np.float32)
        raw[0] = 1.0
        raw[1] = 3.0
        raw[2] = 100.0
        raw[3] = 200.0
        raw[0, 0, 0, 0] = np.nan  # an isolated missing training observation
        feature_mask = np.asarray([[True, True], [True, False]], dtype=np.bool_)
        raw[:, :, 1, 1] = np.nan
        observation = np.isfinite(raw) & feature_mask[None, None, :, :]
        labels = np.asarray([0, 1, 0, 1], dtype=np.int64)

        result = trainer.prepare_inner_split(
            raw,
            observation,
            feature_mask,
            labels,
            train_indices=[0, 1],
            validation_indices=[2, 3],
        )

        self.assertAlmostEqual(float(result["means"][0, 0]), 2.0, places=6)
        self.assertAlmostEqual(float(result["scales"][0, 0]), 1.0, places=6)
        self.assertAlmostEqual(float(result["medians"][0, 0]), 3.0, places=6)
        self.assertGreater(float(result["X_validation"][:, :, 0, 0].mean()), 90.0)
        self.assertTrue(np.isfinite(result["X_train"]).all())
        self.assertTrue(np.isfinite(result["X_validation"]).all())
        self.assertFalse(result["mask_validation"][:, :, 1, 1].any())
        self.assertTrue(np.all(result["X_train"][:, :, 1, 1] == 0.0))
        self.assertTrue(np.all(result["X_validation"][:, :, 1, 1] == 0.0))

    def test_inner_split_rejects_overlap(self) -> None:
        raw = np.ones((3, 2, 1, 1), dtype=np.float32)
        mask = np.ones_like(raw, dtype=np.bool_)
        feature_mask = np.ones((1, 1), dtype=np.bool_)
        labels = np.asarray([0, 1, 2], dtype=np.int64)
        with self.assertRaises(ValueError):
            trainer.prepare_inner_split(
                raw, mask, feature_mask, labels,
                train_indices=[0, 1], validation_indices=[1, 2],
            )

    def test_metrics_include_macro_f1_and_ranking(self) -> None:
        names = ("a", "b", "c")
        y_true = np.asarray([0, 1, 2, 0], dtype=np.int64)
        logits = np.asarray(
            [
                [3.0, 0.0, 0.0],
                [0.0, 3.0, 0.0],
                [0.0, 0.0, 3.0],
                [0.0, 1.0, 2.0],
            ],
            dtype=np.float64,
        )
        metrics = trainer.classification_metrics(y_true, logits, names)
        self.assertEqual(metrics["n_cases"], 4)
        self.assertAlmostEqual(metrics["accuracy_top1"], 0.75)
        self.assertAlmostEqual(metrics["accuracy_top3"], 1.0)
        self.assertAlmostEqual(metrics["mean_reciprocal_rank"], (1 + 1 + 1 + 1 / 3) / 4)
        self.assertEqual(metrics["confusion_matrix_rows_true_cols_predicted"],
                         [[1, 0, 1], [0, 1, 0], [0, 0, 1]])
        self.assertIn("macro_f1", metrics)
        self.assertEqual(metrics["per_class"]["a"]["support"], 2)

    def test_training_smoke_cpu(self) -> None:
        parser = trainer.build_parser()
        args = parser.parse_args([
            "--max-epochs", "1",
            "--batch-size", "2",
            "--threads", "1",
            "--device", "cpu",
        ])
        torch.set_num_threads(1)
        rng = np.random.default_rng(1234)
        x = rng.normal(size=(4, 6, 11, 5)).astype(np.float32)
        mask = np.ones_like(x, dtype=np.bool_)
        mask[:, :, 10, 2:] = False
        x[:, :, 10, 2:] = 0.0
        labels = np.asarray([0, 1, 2, 3], dtype=np.int64)

        model, history = trainer.fit_model(
            make_adjacency(), x, mask, labels,
            args, torch.device("cpu"), seed=77, epochs=1,
        )
        self.assertEqual(len(history), 1)
        self.assertTrue(np.isfinite(history[0]["train_loss"]))
        model.eval()
        with torch.no_grad():
            logits = model(torch.from_numpy(x), torch.from_numpy(mask))
        self.assertEqual(tuple(logits.shape), (4, 5))
        self.assertTrue(torch.isfinite(logits).all().item())

    def test_actual_prepared_outer_folds_if_available(self) -> None:
        base = REPO_ROOT / "ai/data/processed/rcaeval_training"
        candidates = sorted(
            path for path in base.glob("*")
            if path.is_dir() and (path / "preparation_summary.json").is_file()
        ) if base.exists() else []
        if not candidates:
            self.skipTest("Ignored local RCAEval prepared data is not mounted here.")

        data = trainer.load_prepared_dataset(candidates[-1])
        for fold_number in (1, 2, 3):
            fold = trainer.validate_outer_fold(data, fold_number)
            self.assertEqual(fold["X_train"].shape, (60, 120, 11, 5))
            self.assertEqual(fold["X_test"].shape, (30, 120, 11, 5))
            repetitions = fold["train_repetitions"]
            self.assertEqual(len(repetitions), 2)
            for validation_rep in repetitions:
                train_rows = [r for r in fold["train_rows"]
                              if int(r["repetition"]) != validation_rep]
                validation_rows = [r for r in fold["train_rows"]
                                   if int(r["repetition"]) == validation_rep]
                train_indices = [data.case_index_by_id[r["case_id"]] for r in train_rows]
                validation_indices = [data.case_index_by_id[r["case_id"]] for r in validation_rows]
                prepared = trainer.prepare_inner_split(
                    data.raw, data.observation_mask, data.feature_mask,
                    data.labels, train_indices, validation_indices,
                )
                self.assertEqual(prepared["X_train"].shape, (30, 120, 11, 5))
                self.assertEqual(prepared["X_validation"].shape, (30, 120, 11, 5))
                self.assertTrue(np.isfinite(prepared["X_train"]).all())
                self.assertTrue(np.isfinite(prepared["X_validation"]).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
