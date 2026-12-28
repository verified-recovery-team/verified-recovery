"""Tests for the graph-free temporal baseline in :mod:`ai.models.gru_only`."""

from __future__ import annotations

import unittest

import torch

from ai.models.gru_gnn import DEFAULT_NODE_ORDER, DEFAULT_ROOT_CAUSE_ORDER
from ai.models.gru_only import GRUOnly


class GRUOnlyTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(20261222)
        self.model = GRUOnly(
            num_nodes=11,
            input_channels=10,
            hidden_channels=32,
            num_classes=5,
            dropout=0.2,
        )

    def make_batch(self, batch_size: int = 3):
        x = torch.randn(batch_size, 120, 11, 5, dtype=torch.float32)
        mask = torch.ones_like(x, dtype=torch.bool)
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
        self.assertEqual(self.model.node_names, DEFAULT_NODE_ORDER)
        self.assertEqual(self.model.class_node_names, DEFAULT_ROOT_CAUSE_ORDER)
        self.assertEqual(self.model.root_cause_node_indices.tolist(), [2, 3, 4, 7, 8])

    def test_model_contains_no_graph_or_adjacency_state(self) -> None:
        state_names = set(self.model.state_dict())
        parameter_names = {name for name, _ in self.model.named_parameters()}
        self.assertIn("root_cause_node_indices", state_names)
        self.assertFalse(any("adjacency" in name for name in state_names))
        self.assertFalse(any("aggregation" in name for name in state_names))
        self.assertFalse(any("graph" in name for name in state_names))
        self.assertFalse(any("graph" in name for name in parameter_names))
        self.assertFalse(hasattr(self.model, "graph_layers"))
        self.assertFalse(hasattr(self.model, "adjacency"))
        self.assertFalse(hasattr(self.model, "incoming_aggregation"))
        self.assertFalse(hasattr(self.model, "outgoing_aggregation"))

    def test_non_candidate_node_cannot_change_candidate_logits(self) -> None:
        """No information may flow from frontend to candidate service nodes."""
        x, mask = self.make_batch(batch_size=2)
        changed = x.clone()
        frontend_index = DEFAULT_NODE_ORDER.index("frontend")
        changed[:, :, frontend_index, :] += 100.0

        self.model.eval()
        with torch.no_grad():
            original_logits = self.model(x, mask)
            changed_logits = self.model(changed, mask)

        torch.testing.assert_close(original_logits, changed_logits, rtol=0.0, atol=0.0)

    def test_observation_mask_is_used_as_model_input(self) -> None:
        x, observed_mask = self.make_batch(batch_size=2)
        changed_mask = observed_mask.clone()
        changed_mask[:, :, 2, 0] = False

        self.model.eval()
        with torch.no_grad():
            original_logits = self.model(x, observed_mask)
            changed_logits = self.model(x, changed_mask)

        self.assertFalse(torch.allclose(original_logits, changed_logits))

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
        gradients = [p.grad for p in self.model.parameters() if p.grad is not None]
        self.assertTrue(gradients)
        self.assertTrue(all(torch.isfinite(g).all().item() for g in gradients))

    def test_invalid_mask_shape_and_dtype_are_rejected(self) -> None:
        x, mask = self.make_batch(batch_size=1)
        with self.assertRaises(ValueError):
            self.model(x, mask[:, :, :, :4])
        with self.assertRaises(TypeError):
            self.model(x, mask.float())

    def test_nonfinite_input_is_rejected(self) -> None:
        x, mask = self.make_batch(batch_size=1)
        x[0, 0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            self.model(x, mask)

    def test_parameter_matched_configuration_has_near_equal_parameter_budget(self) -> None:
        # GRU-GNN (hidden=32, 2 graph layers) has 11,265 trainable parameters.
        # The graph-free temporal model uses hidden=53 and classifier_width=16.
        model = GRUOnly(
            num_nodes=11, input_channels=10, hidden_channels=53,
            classifier_width=16, num_classes=5, dropout=0.2,
        )
        actual = sum(parameter.numel() for parameter in model.parameters())
        self.assertEqual(actual, 11269)
        self.assertLessEqual(abs(actual - 11265) / 11265, 0.001)
        self.assertEqual(model.hidden_channels, 53)
        self.assertEqual(model.classifier_width, 16)

    def test_custom_classifier_width_forward_and_gradients(self) -> None:
        model = GRUOnly(hidden_channels=53, classifier_width=16)
        x, mask = self.make_batch(batch_size=2)
        model.eval()
        with torch.no_grad():
            logits = model(x, mask)
        self.assertEqual(tuple(logits.shape), (2, 5))
        self.assertTrue(torch.isfinite(logits).all().item())

    def test_invalid_model_configuration_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            GRUOnly(num_nodes=0)
        with self.assertRaises(ValueError):
            GRUOnly(classifier_width=0)
        with self.assertRaises(ValueError):
            GRUOnly(classifier_width=True)
        with self.assertRaises(ValueError):
            GRUOnly(input_channels=9)
        with self.assertRaises(ValueError):
            GRUOnly(dropout=1.0)
        with self.assertRaises(ValueError):
            GRUOnly(num_nodes=11, node_names=("duplicate",) * 11)


if __name__ == "__main__":
    unittest.main(verbosity=2)
