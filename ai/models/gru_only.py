"""Temporal-only GRU baseline for service-level root-cause ranking.

This model is the graph-removal ablation of :class:`ai.models.gru_gnn.GRUGNN`.
It preserves the shared per-node GRU, learned temporal attention, temporal
pooling, dropout, and shared node classifier. It deliberately performs no
inter-node communication and has no adjacency input or graph parameters.

Input contract
--------------
``x``:
    Finite, imputed and fold-normalized telemetry with shape
    ``[batch, time, nodes, telemetry_features]``.
``observation_mask``:
    Boolean tensor with exactly the same shape. True means the original value
    was observed; False means it was missing/imputed or structurally absent.

The two tensors are concatenated on the feature dimension before the GRU.
For the prepared five telemetry channels, ``input_channels`` is therefore 10.

The output order matches the prepared RCAEval label map:
    checkoutservice, currencyservice, emailservice,
    productcatalogservice, recommendationservice.
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor, nn

from ai.models.gru_gnn import DEFAULT_NODE_ORDER, DEFAULT_ROOT_CAUSE_ORDER


class GRUOnly(nn.Module):
    """Shared temporal encoder with no graph or cross-node message passing.

    Each node's sequence is encoded independently using shared GRU weights.
    Temporal attention pools each sequence to one node embedding. The shared
    node scorer is applied to all nodes, after which only the five configured
    root-cause service nodes are returned in canonical label order.

    Parameters
    ----------
    num_nodes:
        Number of nodes in the input tensor. Defaults to the canonical
        11-node Online Boutique order.
    input_channels:
        Number of input channels after concatenating telemetry and its
        observation mask. Must be even; use 10 for the current dataset.
    hidden_channels:
        GRU and node-embedding width. Default: 32.
    classifier_width:
        Hidden width of the shared node-scoring MLP. Defaults to
        ``max(hidden_channels // 2, 8)``. Set explicitly for parameter-budget
        matching experiments.
    num_classes:
        Number of candidate root-cause services. Default: 5.
    dropout:
        Dropout probability applied after temporal pooling and in the shared
        node classifier.
    node_names:
        Names in the same order as the node dimension of the input tensor.
    class_node_names:
        Nodes to score, in output-label order.
    """

    def __init__(
        self,
        num_nodes: int = len(DEFAULT_NODE_ORDER),
        input_channels: int = 10,
        hidden_channels: int = 32,
        num_classes: int = 5,
        dropout: float = 0.2,
        node_names: Sequence[str] = DEFAULT_NODE_ORDER,
        class_node_names: Sequence[str] = DEFAULT_ROOT_CAUSE_ORDER,
        classifier_width: int | None = None,
    ) -> None:
        super().__init__()

        if not isinstance(num_nodes, int) or isinstance(num_nodes, bool) or num_nodes <= 0:
            raise ValueError("num_nodes must be a positive integer.")
        if not isinstance(input_channels, int) or isinstance(input_channels, bool) or input_channels <= 0:
            raise ValueError("input_channels must be a positive integer.")
        if input_channels % 2 != 0:
            raise ValueError(
                "input_channels must be even because forward concatenates "
                "telemetry and an equally sized observation mask."
            )
        if not isinstance(hidden_channels, int) or isinstance(hidden_channels, bool) or hidden_channels <= 0:
            raise ValueError("hidden_channels must be a positive integer.")
        if (classifier_width is not None and
                (not isinstance(classifier_width, int) or isinstance(classifier_width, bool)
                 or classifier_width <= 0)):
            raise ValueError("classifier_width must be None or a positive integer.")
        if not isinstance(num_classes, int) or isinstance(num_classes, bool) or num_classes <= 0:
            raise ValueError("num_classes must be a positive integer.")
        if not isinstance(dropout, (int, float)) or isinstance(dropout, bool):
            raise TypeError("dropout must be a real number.")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout must be in the interval [0, 1).")

        resolved_node_names = tuple(node_names)
        resolved_class_names = tuple(class_node_names)
        if len(resolved_node_names) != num_nodes:
            raise ValueError(
                "node_names length must match num_nodes: "
                f"{len(resolved_node_names)} != {num_nodes}."
            )
        if len(set(resolved_node_names)) != len(resolved_node_names):
            raise ValueError("node_names must be unique.")
        if len(resolved_class_names) != num_classes:
            raise ValueError(
                "class_node_names length must equal num_classes: "
                f"{len(resolved_class_names)} != {num_classes}."
            )
        if len(set(resolved_class_names)) != len(resolved_class_names):
            raise ValueError("class_node_names must be unique.")

        node_to_index = {name: index for index, name in enumerate(resolved_node_names)}
        missing_classes = [name for name in resolved_class_names if name not in node_to_index]
        if missing_classes:
            raise ValueError(
                "Every root-cause class must refer to an input node; missing: "
                + ", ".join(missing_classes)
            )

        self.num_nodes = num_nodes
        self.input_channels = input_channels
        self.telemetry_channels = input_channels // 2
        self.hidden_channels = hidden_channels
        self.classifier_width = (
            max(hidden_channels // 2, 8)
            if classifier_width is None else classifier_width
        )
        self.num_classes = num_classes
        self.node_names = resolved_node_names
        self.class_node_names = resolved_class_names
        self.dropout_probability = float(dropout)

        self.register_buffer(
            "root_cause_node_indices",
            torch.tensor(
                [node_to_index[name] for name in resolved_class_names],
                dtype=torch.long,
            ),
        )

        # These temporal modules mirror the GRU-GNN before its graph layers.
        # The same encoder is shared across all nodes; nodes are not mixed.
        self.temporal_encoder = nn.GRU(
            input_size=input_channels,
            hidden_size=hidden_channels,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )
        self.temporal_attention = nn.Linear(hidden_channels, 1, bias=False)
        self.temporal_dropout = nn.Dropout(float(dropout))

        self.node_classifier = nn.Sequential(
            nn.Linear(hidden_channels, self.classifier_width),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.classifier_width, 1),
        )

    def forward(self, x: Tensor, observation_mask: Tensor) -> Tensor:
        """Return raw root-cause logits with shape ``[batch, num_classes]``."""
        if not isinstance(x, Tensor):
            raise TypeError(f"x must be a torch.Tensor; got {type(x).__name__}.")
        if not isinstance(observation_mask, Tensor):
            raise TypeError("observation_mask must be a torch.Tensor.")
        if x.ndim != 4:
            raise ValueError(
                "x must have shape [batch, time, nodes, features]; "
                f"got {tuple(x.shape)}."
            )
        if not x.is_floating_point():
            raise TypeError(f"x must have a floating-point dtype; got {x.dtype}.")
        if observation_mask.dtype != torch.bool:
            raise TypeError(
                "observation_mask must have dtype torch.bool; "
                f"got {observation_mask.dtype}."
            )
        if tuple(observation_mask.shape) != tuple(x.shape):
            raise ValueError(
                "observation_mask must have exactly the same shape as x; "
                f"got {tuple(observation_mask.shape)} vs {tuple(x.shape)}."
            )
        if x.shape[0] <= 0 or x.shape[1] <= 0:
            raise ValueError("batch size and time length must both be positive.")
        if x.shape[2] != self.num_nodes:
            raise ValueError(
                f"x contains {x.shape[2]} nodes but model expects {self.num_nodes}."
            )
        if x.shape[3] != self.telemetry_channels:
            raise ValueError(
                "x feature count must equal input_channels / 2 because the "
                f"mask is concatenated: expected {self.telemetry_channels}, "
                f"got {x.shape[3]}."
            )
        if observation_mask.device != x.device:
            raise ValueError("x and observation_mask must be on the same device.")
        if x.device != self.temporal_encoder.weight_ih_l0.device:
            raise ValueError(
                "Input tensors and model must be on the same device. "
                "Move the model with model.to(x.device)."
            )
        if not bool(torch.isfinite(x).all()):
            raise ValueError(
                "x must contain finite, preprocessed values. Impute missing "
                "telemetry before calling the model and represent missingness "
                "with observation_mask."
            )

        batch_size, time_steps, node_count, feature_count = x.shape
        parameter_dtype = self.temporal_encoder.weight_ih_l0.dtype
        values = x.to(dtype=parameter_dtype)
        observed = observation_mask.to(dtype=parameter_dtype)

        # Fold nodes into the batch dimension. The GRU weights are shared, but
        # each node's sequence is processed independently of every other node.
        node_values = values.permute(0, 2, 1, 3).reshape(
            batch_size * node_count, time_steps, feature_count
        )
        node_masks = observed.permute(0, 2, 1, 3).reshape(
            batch_size * node_count, time_steps, feature_count
        )
        temporal_input = torch.cat((node_values, node_masks), dim=-1)

        temporal_states, _ = self.temporal_encoder(temporal_input)
        attention_weights = torch.softmax(
            self.temporal_attention(temporal_states).squeeze(-1), dim=1
        )
        node_embeddings = torch.sum(
            temporal_states * attention_weights.unsqueeze(-1), dim=1
        )
        node_embeddings = self.temporal_dropout(node_embeddings).reshape(
            batch_size, node_count, self.hidden_channels
        )

        node_logits = self.node_classifier(node_embeddings).squeeze(-1)
        return node_logits.index_select(1, self.root_cause_node_indices)


__all__ = ["GRUOnly"]
