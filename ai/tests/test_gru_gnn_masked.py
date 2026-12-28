"""Tests for per-sample dynamic node masking in MaskedGRUGNN."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from ai.models.gru_gnn import (  # noqa: E402
    DEFAULT_NODE_ORDER,
    DEFAULT_ROOT_CAUSE_ORDER,
    GRUGNN,
)
from ai.models.gru_gnn_masked import (  # noqa: E402
    MaskedGRUGNN,
    build_masked_aggregations,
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
    indices = {name: index for index, name in enumerate(DEFAULT_NODE_ORDER)}
    adjacency = torch.zeros(
        (len(indices), len(indices)),
        dtype=torch.float32,
    )
    for source, target in EDGE_PAIRS:
        adjacency[indices[source], indices[target]] = 1.0
    return adjacency


class MaskedGRUGNNTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(20261225)
        self.adjacency = online_boutique_adjacency()

        self.original = GRUGNN(
            adjacency=self.adjacency,
            input_channels=10,
            hidden_channels=32,
            num_classes=5,
        )
        self.model = MaskedGRUGNN(
            adjacency=self.adjacency,
            input_channels=10,
            hidden_channels=32,
            num_classes=5,
        )
        self.model.load_state_dict(self.original.state_dict())

        self.original.eval()
        self.model.eval()

        self.redis_index = DEFAULT_NODE_ORDER.index("redis-cart")
        self.cart_index = DEFAULT_NODE_ORDER.index("cartservice")

    def make_batch(self, batch_size: int = 3):
        x = torch.randn(batch_size, 12, 11, 5, dtype=torch.float32)
        mask = torch.ones_like(x, dtype=torch.bool)

        # Match the existing RE2 feature contract: Redis CPU/MEM are present,
        # while Redis latency/workload channels are structurally unavailable.
        mask[:, :, self.redis_index, 2:] = False
        x[:, :, self.redis_index, 2:] = 0.0
        return x, mask

    def test_all_nodes_available_matches_original_gnn(self) -> None:
        x, mask = self.make_batch()

        with torch.no_grad():
            expected = self.original(x, mask)
            actual = self.model(x, mask)

        self.assertEqual(tuple(actual.shape), (3, 5))
        torch.testing.assert_close(
            actual,
            expected,
            rtol=1e-5,
            atol=1e-6,
        )

    def test_masked_redis_disables_its_incident_edge(self) -> None:
        node_available = torch.ones((1, 11), dtype=torch.bool)
        node_available[0, self.redis_index] = False

        incoming, outgoing = build_masked_aggregations(
            self.adjacency,
            node_available,
        )

        # cartservice -> redis-cart is disabled in both aggregation directions.
        self.assertEqual(
            outgoing[0, self.cart_index, self.redis_index].item(),
            0.0,
        )
        self.assertEqual(
            incoming[0, self.redis_index, self.cart_index].item(),
            0.0,
        )

        # cartservice has no other outgoing edge in this graph.
        self.assertEqual(outgoing[0, self.cart_index].sum().item(), 0.0)

        # Its incoming application-service edges remain available.
        frontend = DEFAULT_NODE_ORDER.index("frontend")
        checkout = DEFAULT_NODE_ORDER.index("checkoutservice")
        self.assertGreater(incoming[0, self.cart_index, frontend].item(), 0.0)
        self.assertGreater(incoming[0, self.cart_index, checkout].item(), 0.0)

        # The unavailable Redis node has no active incoming or outgoing rows.
        self.assertEqual(incoming[0, self.redis_index].sum().item(), 0.0)
        self.assertEqual(outgoing[0, self.redis_index].sum().item(), 0.0)

    def test_unobserved_redis_values_cannot_change_logits(self) -> None:
        x, mask = self.make_batch(batch_size=2)
        mask[:, :, self.redis_index, :] = False

        changed_x = x.clone()
        changed_x[:, :, self.redis_index, :] = (
            torch.randn_like(changed_x[:, :, self.redis_index, :]) * 1000.0
        )

        with torch.no_grad():
            expected = self.model(x, mask)
            actual = self.model(changed_x, mask)

        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)

    def test_batch_can_mix_available_and_unavailable_redis(self) -> None:
        x, mask = self.make_batch(batch_size=2)

        # First sample has Redis CPU/MEM. Second sample has no Redis telemetry.
        mask[1, :, self.redis_index, :] = False

        with torch.no_grad():
            batch_logits = self.model(x, mask)
            first_logits = self.model(x[0:1], mask[0:1])
            second_logits = self.model(x[1:2], mask[1:2])

        torch.testing.assert_close(
            batch_logits[0:1], first_logits, rtol=1e-5, atol=1e-6
        )
        torch.testing.assert_close(
            batch_logits[1:2], second_logits, rtol=1e-5, atol=1e-6
        )

    def test_unavailable_root_cause_candidate_is_rejected(self) -> None:
        x, mask = self.make_batch(batch_size=1)
        email_index = DEFAULT_NODE_ORDER.index("emailservice")
        mask[:, :, email_index, :] = False

        with self.assertRaisesRegex(ValueError, "root-cause candidate"):
            self.model(x, mask)

    def test_checkpoint_parameter_layout_matches_original(self) -> None:
        self.assertEqual(
            set(self.original.state_dict()),
            set(self.model.state_dict()),
        )
        self.assertEqual(
            sum(p.numel() for p in self.original.parameters()),
            sum(p.numel() for p in self.model.parameters()),
        )
        self.assertEqual(
            self.model.class_node_names,
            DEFAULT_ROOT_CAUSE_ORDER,
        )

    def test_backward_pass_has_finite_gradients(self) -> None:
        x, mask = self.make_batch(batch_size=2)
        mask[1, :, self.redis_index, :] = False
        x.requires_grad_(True)

        self.model.train()
        logits = self.model(x, mask)
        labels = torch.tensor([0, 1], dtype=torch.long)
        loss = torch.nn.functional.cross_entropy(logits, labels)
        loss.backward()

        self.assertTrue(torch.isfinite(loss).item())
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all().item())

        gradients = [
            p.grad for p in self.model.parameters()
            if p.grad is not None
        ]
        self.assertTrue(gradients)
        self.assertTrue(
            all(torch.isfinite(gradient).all().item() for gradient in gradients)
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
