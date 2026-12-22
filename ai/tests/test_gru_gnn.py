"""Unit and prepared-data smoke tests for :mod:`ai.models.gru_gnn`.

Run from the repository root with:
    python -m unittest discover -s ai/tests -p 'test_gru_gnn.py' -v

The prepared-data integration test is skipped when the local ignored dataset
folder is not present. No test performs model training or changes project data.
"""

from __future__ import annotations

import csv
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIRECTORY = REPOSITORY_ROOT / "ai" / "models"
sys.path.insert(0, str(MODEL_DIRECTORY))

from gru_gnn import (  # noqa: E402
    DEFAULT_NODE_ORDER,
    DEFAULT_ROOT_CAUSE_ORDER,
    GRUGNN,
)


EDGE_PAIRS = (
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


def online_boutique_adjacency() -> torch.Tensor:
    """Build the same 11-node, 15-directed-edge graph as graph.json."""
    indices = {name: index for index, name in enumerate(DEFAULT_NODE_ORDER)}
    adjacency = torch.zeros((len(indices), len(indices)), dtype=torch.float32)
    for source, target in EDGE_PAIRS:
        adjacency[indices[source], indices[target]] = 1.0
    return adjacency


class GRUGNNTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(20261222)
        self.adjacency = online_boutique_adjacency()
        self.model = GRUGNN(
            adjacency=self.adjacency,
            input_channels=10,
            hidden_channels=32,
            num_classes=5,
        )

    def make_batch(self, batch_size: int = 3):
        x = torch.randn(batch_size, 120, 11, 5, dtype=torch.float32)
        mask = torch.ones_like(x, dtype=torch.bool)
        # Match the prepared data: Redis has cpu/mem only; the last three
        # channels are structurally unavailable at every timestep.
        mask[:, :, 10, 2:] = False
        x[:, :, 10, 2:] = 0.0
        return x, mask

    def test_forward_shape_finite_and_cpu(self) -> None:
        x, mask = self.make_batch()
        self.model.eval()
        with torch.no_grad():
            logits = self.model(x, mask)
        self.assertEqual(tuple(logits.shape), (3, 5))
        self.assertEqual(logits.device.type, "cpu")
        self.assertTrue(torch.isfinite(logits).all().item())

    def test_class_order_matches_prepared_label_map(self) -> None:
        self.assertEqual(
            self.model.class_node_names,
            DEFAULT_ROOT_CAUSE_ORDER,
        )
        self.assertEqual(
            self.model.root_cause_node_indices.tolist(),
            [2, 3, 4, 7, 8],
        )

    def test_directed_aggregation_respects_edge_orientation(self) -> None:
        node = {name: index for index, name in enumerate(DEFAULT_NODE_ORDER)}
        frontend = node["frontend"]
        checkout = node["checkoutservice"]

        # Given frontend -> checkoutservice:
        # checkout aggregates frontend as an incoming predecessor;
        # frontend aggregates checkoutservice as an outgoing successor.
        self.assertGreater(
            self.model.incoming_aggregation[checkout, frontend].item(), 0.0
        )
        self.assertGreater(
            self.model.outgoing_aggregation[frontend, checkout].item(), 0.0
        )
        self.assertEqual(
            self.model.incoming_aggregation[frontend, checkout].item(), 0.0
        )
        self.assertEqual(
            self.model.outgoing_aggregation[checkout, frontend].item(), 0.0
        )

    def test_observation_mask_is_used_as_model_input(self) -> None:
        x, observed_mask = self.make_batch(batch_size=2)
        all_missing_mask = observed_mask.clone()
        # Change only the observation metadata for one supported telemetry
        # channel; the numeric tensor remains identical.
        all_missing_mask[:, :, 2, 0] = False

        self.model.eval()
        with torch.no_grad():
            observed_logits = self.model(x, observed_mask)
            changed_mask_logits = self.model(x, all_missing_mask)

        self.assertFalse(
            torch.allclose(observed_logits, changed_mask_logits),
            "Changing the observation mask should affect the model output.",
        )

    def test_backward_pass_has_finite_gradients(self) -> None:
        x, mask = self.make_batch(batch_size=4)
        x.requires_grad_(True)
        labels = torch.tensor([0, 1, 2, 3], dtype=torch.long)

        self.model.train()
        logits = self.model(x, mask)
        loss = torch.nn.functional.cross_entropy(logits, labels)
        loss.backward()

        self.assertTrue(torch.isfinite(loss).item())
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all().item())

        parameter_gradients = [
            parameter.grad
            for parameter in self.model.parameters()
            if parameter.requires_grad and parameter.grad is not None
        ]
        self.assertTrue(parameter_gradients, "No model parameter received a gradient.")
        self.assertTrue(
            all(torch.isfinite(gradient).all().item() for gradient in parameter_gradients)
        )

    def test_graph_constants_are_checkpoint_buffers(self) -> None:
        state = self.model.state_dict()
        self.assertIn("adjacency", state)
        self.assertIn("incoming_aggregation", state)
        self.assertIn("outgoing_aggregation", state)
        self.assertIn("root_cause_node_indices", state)
        self.assertNotIn("adjacency", dict(self.model.named_parameters()))

    def test_invalid_mask_shape_and_dtype_are_rejected(self) -> None:
        x, mask = self.make_batch(batch_size=1)
        self.model.eval()
        with self.assertRaises(ValueError):
            self.model(x, mask[:, :, :, :4])
        with self.assertRaises(TypeError):
            self.model(x, mask.float())

    def test_nonfinite_input_is_rejected(self) -> None:
        x, mask = self.make_batch(batch_size=1)
        x[0, 0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            self.model(x, mask)

    def test_actual_prepared_fold_if_available(self) -> None:
        run = (
            REPOSITORY_ROOT
            / "ai/data/processed/rcaeval_training/20261222T183854Z"
        )
        fold = run / "fold_1"
        required = (
            run / "adjacency.npy",
            fold / "X_train.npy",
            fold / "observation_mask_train.npy",
        )
        if not all(path.is_file() for path in required):
            self.skipTest("Local ignored RCAEval prepared fold is not present.")

        adjacency = np.load(run / "adjacency.npy", allow_pickle=False)
        raw = np.load(run / "X_raw.npy", allow_pickle=False)
        observation_mask = np.load(
            run / "observation_mask.npy", allow_pickle=False
        )
        feature_mask = np.load(run / "feature_mask.npy", allow_pickle=False)

        # Re-check the concrete preprocessing contract reported for this run:
        # isolated missing values and structurally unavailable Redis channels
        # must all be represented as unobserved, never as observed zeros.
        self.assertEqual(raw.shape, (90, 120, 11, 5))
        self.assertEqual(observation_mask.shape, raw.shape)
        self.assertEqual(feature_mask.shape, (11, 5))
        self.assertEqual(int(np.isnan(raw).sum()), 32406)
        self.assertEqual(int(observation_mask.sum()), 561594)
        self.assertTrue(np.array_equal(np.isfinite(raw), observation_mask))
        self.assertEqual(adjacency.shape, (11, 11))
        self.assertEqual(int(np.count_nonzero(adjacency)), 15)
        unsupported = ~feature_mask[None, None, :, :]
        self.assertEqual(int((observation_mask & unsupported).sum()), 0)
        unsupported_full = np.broadcast_to(unsupported, raw.shape)
        self.assertTrue(np.isnan(raw[unsupported_full]).all())

        # Check each complete leave-one-repetition-out fold before using one.
        for fold_number in (1, 2, 3):
            fold_dir = run / f"fold_{fold_number}"
            x_train_all = np.load(fold_dir / "X_train.npy", allow_pickle=False)
            x_test_all = np.load(fold_dir / "X_test.npy", allow_pickle=False)
            mask_train_all = np.load(
                fold_dir / "observation_mask_train.npy", allow_pickle=False
            )
            mask_test_all = np.load(
                fold_dir / "observation_mask_test.npy", allow_pickle=False
            )
            y_train_all = np.load(fold_dir / "y_train.npy", allow_pickle=False)
            y_test_all = np.load(fold_dir / "y_test.npy", allow_pickle=False)

            self.assertEqual(x_train_all.shape, (60, 120, 11, 5))
            self.assertEqual(x_test_all.shape, (30, 120, 11, 5))
            self.assertEqual(mask_train_all.shape, x_train_all.shape)
            self.assertEqual(mask_test_all.shape, x_test_all.shape)
            self.assertEqual(mask_train_all.dtype, np.bool_)
            self.assertEqual(mask_test_all.dtype, np.bool_)
            self.assertTrue(np.isfinite(x_train_all).all())
            self.assertTrue(np.isfinite(x_test_all).all())
            self.assertEqual(
                np.bincount(y_train_all, minlength=5).tolist(),
                [12, 12, 12, 12, 12],
            )
            self.assertEqual(
                np.bincount(y_test_all, minlength=5).tolist(),
                [6, 6, 6, 6, 6],
            )

            with (fold_dir / "train_cases.csv").open(newline="") as handle:
                train_cases = list(csv.DictReader(handle))
            with (fold_dir / "test_cases.csv").open(newline="") as handle:
                test_cases = list(csv.DictReader(handle))
            train_ids = {row["case_id"] for row in train_cases}
            test_ids = {row["case_id"] for row in test_cases}
            self.assertEqual(len(train_ids & test_ids), 0)
            self.assertEqual(len(train_ids | test_ids), 90)
            held_out = str(fold_number)
            self.assertEqual(
                {row["repetition"] for row in test_cases}, {held_out}
            )
            self.assertEqual(
                {row["repetition"] for row in train_cases},
                {str(value) for value in (1, 2, 3) if value != fold_number},
            )

        x_train = np.load(fold / "X_train.npy", allow_pickle=False)
        mask_train = np.load(
            fold / "observation_mask_train.npy", allow_pickle=False
        )
        model = GRUGNN(
            adjacency=adjacency,
            input_channels=10,
            hidden_channels=32,
            num_classes=5,
        )
        model.eval()
        with torch.no_grad():
            actual_logits = model(
                torch.from_numpy(x_train[:2]),
                torch.from_numpy(mask_train[:2]),
            )

        self.assertEqual(tuple(actual_logits.shape), (2, 5))
        self.assertTrue(torch.isfinite(actual_logits).all().item())


if __name__ == "__main__":
    unittest.main(verbosity=2)
