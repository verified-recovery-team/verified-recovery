"""Tests for the isolated GRU-only ablation training entry point."""

from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ai.models.gru_only import GRUOnly
from ai.scripts.training import train_gru_only as ablation
from ai.scripts.training import train_gru_gnn as shared_runner


class GRUOnlyRunnerTests(unittest.TestCase):
    def test_parser_uses_separate_output_and_omits_graph_layers(self) -> None:
        parser = ablation.build_parser()
        args = parser.parse_args(["--dry-run"])
        self.assertEqual(args.output_dir, "ai/data/experiments/gru_only")
        self.assertTrue(args.dry_run)
        self.assertFalse(any(a.dest == "graph_layers" for a in parser._actions))
        self.assertIsNone(args.classifier_width)
        matched = parser.parse_args(["--hidden-channels", "53", "--classifier-width", "16"])
        self.assertEqual(matched.hidden_channels, 53)
        self.assertEqual(matched.classifier_width, 16)

    def test_factory_ignores_adjacency_edges(self) -> None:
        adjacency_a = np.zeros((11, 11), dtype=np.float32)
        adjacency_a[0, 1] = 1.0
        adjacency_b = np.ones((11, 11), dtype=np.float32) - np.eye(11, dtype=np.float32)
        args = SimpleNamespace(hidden_channels=32, dropout=0.2)

        torch.manual_seed(77)
        model_a = ablation.make_gru_only_model(adjacency_a, args)
        torch.manual_seed(77)
        model_b = ablation.make_gru_only_model(adjacency_b, args)

        self.assertIsInstance(model_a, GRUOnly)
        self.assertEqual(
            sum(parameter.numel() for parameter in model_a.parameters()), 4801
        )
        self.assertEqual(set(model_a.state_dict()), set(model_b.state_dict()))
        for key, value in model_a.state_dict().items():
            torch.testing.assert_close(value, model_b.state_dict()[key])

    def test_factory_builds_parameter_matched_architecture(self) -> None:
        args = SimpleNamespace(hidden_channels=53, classifier_width=16, dropout=0.2)
        adjacency = np.zeros((11, 11), dtype=np.float32)
        adjacency[0, 1] = 1.0
        model = ablation.make_gru_only_model(adjacency, args)
        actual = sum(parameter.numel() for parameter in model.parameters())
        self.assertEqual(actual, 11269)
        self.assertEqual(model.hidden_channels, 53)
        self.assertEqual(model.classifier_width, 16)

    def test_factory_rejects_wrong_node_count(self) -> None:
        args = SimpleNamespace(hidden_channels=32, dropout=0.2)
        with self.assertRaises(ValueError):
            ablation.make_gru_only_model(np.zeros((10, 10), dtype=np.float32), args)

    def test_shared_training_fit_smoke_cpu(self) -> None:
        parser = ablation.build_parser()
        args = parser.parse_args([
            "--max-epochs", "1",
            "--batch-size", "2",
            "--threads", "1",
            "--device", "cpu",
        ])
        args.graph_layers = 0

        rng = np.random.default_rng(1234)
        x = rng.normal(size=(4, 6, 11, 5)).astype(np.float32)
        mask = np.ones_like(x, dtype=np.bool_)
        mask[:, :, 10, 2:] = False
        x[:, :, 10, 2:] = 0.0
        labels = np.asarray([0, 1, 2, 3], dtype=np.int64)
        adjacency = np.zeros((11, 11), dtype=np.float32)
        adjacency[0, 1] = 1.0

        previous_factory = shared_runner.make_model
        shared_runner.make_model = ablation.make_gru_only_model
        try:
            model, history = shared_runner.fit_model(
                adjacency, x, mask, labels, args,
                torch.device("cpu"), seed=77, epochs=1,
            )
        finally:
            shared_runner.make_model = previous_factory

        self.assertIsInstance(model, GRUOnly)
        self.assertEqual(len(history), 1)
        self.assertTrue(np.isfinite(history[0]["train_loss"]))
        model.eval()
        with torch.no_grad():
            logits = model(torch.from_numpy(x), torch.from_numpy(mask))
        self.assertEqual(tuple(logits.shape), (4, 5))
        self.assertTrue(torch.isfinite(logits).all().item())

    def test_run_wrapper_sets_accurate_model_metadata_and_restores_globals(self) -> None:
        original_run = shared_runner.run
        original_factory = shared_runner.make_model
        original_writer = shared_runner.write_json
        writes = []

        def fake_writer(path, payload):
            writes.append((Path(path).name, payload))

        def fake_run(args):
            model = shared_runner.make_model(
                np.zeros((11, 11), dtype=np.float32),
                SimpleNamespace(hidden_channels=53, classifier_width=16, dropout=0.2),
            )
            payload = {
                "arguments": {"classifier_width": 16},
                "model": {
                    "class": "GRUGNN", "graph_layers": 2,
                    "hidden_channels": 53,
                    "input_channels_after_mask_concat": 10,
                },
            }
            shared_runner.write_json(Path("run_config.json"), payload)
            return model

        shared_runner.run = fake_run
        shared_runner.write_json = fake_writer
        try:
            result = ablation.run_ablation(SimpleNamespace(classifier_width=16))
            self.assertIsInstance(result, GRUOnly)
            self.assertEqual(len(writes), 1)
            self.assertEqual(writes[0][0], "run_config.json")
            model_config = writes[0][1]["model"]
            self.assertEqual(model_config["class"], "GRUOnly")
            self.assertEqual(model_config["graph_layers"], 0)
            self.assertFalse(model_config["graph_message_passing"])
            self.assertFalse(model_config["adjacency_used"])
            self.assertEqual(model_config["classifier_width"], 16)
            self.assertEqual(model_config["trainable_parameter_count"], 11269)
            self.assertEqual(
                model_config["parameter_matching"]["target_trainable_parameters"],
                11265,
            )
            self.assertEqual(model_config["parameter_matching"]["difference_parameters"], 4)
        finally:
            shared_runner.run = original_run
            shared_runner.make_model = original_factory
            shared_runner.write_json = original_writer

        self.assertIs(shared_runner.make_model, original_factory)
        self.assertIs(shared_runner.write_json, original_writer)


if __name__ == "__main__":
    unittest.main(verbosity=2)
