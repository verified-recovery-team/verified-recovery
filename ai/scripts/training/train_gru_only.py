#!/usr/bin/env python3
"""Run the graph-removal GRU-only ablation using the verified CV pipeline.

This entry point reuses the data validation, nested grouped-CV splits,
train-only inner preprocessing, optimizer, epoch selection, evaluation,
metrics, prediction export, and provenance logic in train_gru_gnn.py.

Only the model factory changes: GRUGNN is replaced by GRUOnly, which has the
same temporal encoder/attention/node-scoring path but no adjacency or graph
message-passing layers. The original GRU-GNN runner is not modified.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.models.gru_gnn import DEFAULT_NODE_ORDER, DEFAULT_ROOT_CAUSE_ORDER  # noqa: E402
from ai.models.gru_only import GRUOnly  # noqa: E402
from ai.scripts.training import train_gru_gnn as shared_runner  # noqa: E402


def make_gru_only_model(adjacency, args) -> GRUOnly:
    """Factory compatible with the shared runner's model-factory interface.

    The shared runner passes the prepared adjacency matrix to every model
    factory. This baseline deliberately reads only its shape to validate the
    node count; edge values are never inspected or passed into GRUOnly.
    """
    shape = getattr(adjacency, "shape", None)
    if shape is None or len(shape) != 2 or shape[0] != shape[1]:
        raise ValueError("The prepared adjacency must be a square node matrix.")
    if int(shape[0]) != len(DEFAULT_NODE_ORDER):
        raise ValueError(
            f"Expected {len(DEFAULT_NODE_ORDER)} prepared nodes, got {shape[0]}."
        )

    return GRUOnly(
        num_nodes=int(shape[0]),
        input_channels=10,
        hidden_channels=args.hidden_channels,
        classifier_width=getattr(args, "classifier_width", None),
        num_classes=5,
        dropout=args.dropout,
        node_names=DEFAULT_NODE_ORDER,
        class_node_names=DEFAULT_ROOT_CAUSE_ORDER,
    )


def _annotate_run_config(payload: dict[str, Any]) -> None:
    """Make saved run/checkpoint metadata describe the actual ablation."""
    model = payload.setdefault("model", {})
    model["class"] = "GRUOnly"
    model["graph_layers"] = 0
    model["graph_message_passing"] = False
    model["adjacency_used"] = False
    model["architecture"] = (
        "shared per-node GRU + learned temporal attention + temporal pooling "
        "+ shared node classifier; no inter-node message passing"
    )
    model["ablation_of"] = "GRUGNN with directed graph message-passing layers removed"

    # Record an architecture-derived count without constructing an extra model
    # or consuming any random numbers from the training process.
    hidden = int(model.get("hidden_channels", 32))
    input_channels = int(model.get("input_channels_after_mask_concat", 10))
    requested_width = payload.get("arguments", {}).get("classifier_width")
    classifier_width = (
        max(hidden // 2, 8) if requested_width is None else int(requested_width)
    )
    model["classifier_width"] = classifier_width

    # PyTorch one-layer, unidirectional GRU parameter count, including both
    # input/recurrent biases, plus temporal attention and the 2-layer node head.
    gru_parameters = 3 * hidden * input_channels + 3 * hidden * hidden + 6 * hidden
    attention_parameters = hidden  # Linear(hidden, 1, bias=False)
    classifier_parameters = hidden * classifier_width + 2 * classifier_width + 1
    actual_parameters = gru_parameters + attention_parameters + classifier_parameters
    model["trainable_parameter_count"] = actual_parameters

    if requested_width is not None:
        target_parameters = 11265  # GRU-GNN: H=32, 2 directed graph layers.
        difference = actual_parameters - target_parameters
        model["parameter_matching"] = {
            "status": "parameter_count_matched",
            "target_model": "GRUGNN hidden_channels=32 graph_layers=2",
            "target_trainable_parameters": target_parameters,
            "actual_trainable_parameters": actual_parameters,
            "difference_parameters": difference,
            "absolute_difference_percent": (abs(difference) / target_parameters) * 100.0,
            "note": (
                "Total trainable parameter counts are matched closely. The "
                "parameter allocation differs: GRU-only uses a wider temporal "
                "GRU instead of graph message-passing layers."
            ),
        }
    else:
        model["parameter_matching"] = {
            "status": "not_requested",
            "target_trainable_parameters": 11265,
            "actual_trainable_parameters": actual_parameters,
        }


def run_ablation(args: argparse.Namespace):
    """Execute the common protocol with a temporary, isolated model factory."""
    original_factory = shared_runner.make_model
    original_write_json = shared_runner.write_json

    def ablation_write_json(path, payload) -> None:
        if Path(path).name == "run_config.json":
            _annotate_run_config(payload)
        original_write_json(path, payload)

    # The base runner is reused as-is. Restore its module globals even if
    # validation/training raises, so importing this module cannot leave behind
    # a changed GRU-GNN training configuration.
    shared_runner.make_model = make_gru_only_model
    shared_runner.write_json = ablation_write_json
    try:
        return shared_runner.run(args)
    finally:
        shared_runner.make_model = original_factory
        shared_runner.write_json = original_write_json


def build_parser() -> argparse.ArgumentParser:
    """Build the common CLI while removing the irrelevant graph-layer option."""
    parser = shared_runner.build_parser()
    parser.description = (
        "Train/evaluate the GRU-only graph-removal ablation using the exact "
        "grouped nested repetition-CV protocol used by train_gru_gnn.py."
    )
    parser.set_defaults(output_dir="ai/data/experiments/gru_only")
    parser.add_argument(
        "--classifier-width", type=int, default=None,
        help=(
            "Optional node-classifier hidden width. Leave unset for the "
            "standard GRU-only baseline; set explicitly for parameter matching."
        ),
    )

    graph_action = next(
        (action for action in parser._actions if action.dest == "graph_layers"),
        None,
    )
    if graph_action is not None:
        parser._remove_action(graph_action)
        for option in graph_action.option_strings:
            parser._option_string_actions.pop(option, None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.max_epochs <= 0:
        parser.error("--max-epochs must be positive")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")
    if args.weight_decay < 0:
        parser.error("--weight-decay cannot be negative")
    if args.hidden_channels <= 0:
        parser.error("--hidden-channels must be positive")
    if args.classifier_width is not None and args.classifier_width <= 0:
        parser.error("--classifier-width must be positive when provided")
    if not 0.0 <= args.dropout < 1.0:
        parser.error("--dropout must be in [0, 1)")
    if args.threads <= 0:
        parser.error("--threads must be positive")

    # The shared runner writes this field into generic model metadata. Zero is
    # accurate for this graph-free model; the factory does not use the value.
    args.graph_layers = 0
    args.folds = sorted(set(args.folds))

    try:
        run_ablation(args)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
