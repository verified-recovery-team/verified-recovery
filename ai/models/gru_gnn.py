"""Temporal, directed-graph model for service-level root-cause ranking.

The model is intentionally limited to neural-network computation. It does not
load datasets, fit preprocessing statistics, train itself, or save checkpoints.

Expected project data contract
------------------------------
Telemetry tensor ``x``:
    [batch, time, nodes, telemetry_features]
Observation mask:
    Boolean tensor with exactly the same shape as ``x``. True means that the
    corresponding telemetry value was observed in the original data; False
    means it was unavailable or imputed during preprocessing.
Adjacency:
    Square matrix where adjacency[u, v] > 0 means node u calls/depends on node
    v. The Online Boutique preparation pipeline uses 11 nodes and 15 directed
    edges in the order declared below.

``input_channels`` is the number of channels after concatenating telemetry
values with the observation mask. Thus, for the current five telemetry
features, use ``input_channels=10``.

The root-cause output order is deliberately aligned with the prepared
RCAEval ``root_cause_labels`` mapping:
    checkoutservice, currencyservice, emailservice,
    productcatalogservice, recommendationservice.

Architecture
------------
1. A shared GRU encodes each node's telemetry sequence independently.
2. Learned temporal attention pools the sequence into one embedding per node.
3. Directed message-passing layers separately aggregate predecessor and
   successor context, preserving the direction of service dependencies.
4. A shared node scorer emits a logit for each eligible root-cause service.

The graph and class-node indices are registered buffers. They move with the
model across devices and are included in ``state_dict`` checkpoints.
"""

from __future__ import annotations

from typing import Sequence, Union

import torch
from torch import Tensor, nn


# These orders match the prepared RCAEval RE2-OB tensors and graph.json.
DEFAULT_NODE_ORDER = (
    "adservice",
    "cartservice",
    "checkoutservice",
    "currencyservice",
    "emailservice",
    "frontend",
    "paymentservice",
    "productcatalogservice",
    "recommendationservice",
    "shippingservice",
    "redis-cart",
)

DEFAULT_ROOT_CAUSE_ORDER = (
    "checkoutservice",
    "currencyservice",
    "emailservice",
    "productcatalogservice",
    "recommendationservice",
)

AdjacencyLike = Union[Tensor, Sequence[Sequence[float]]]


def _row_normalize_nonzero(matrix: Tensor) -> Tensor:
    """Normalize rows by their sum; leave zero-degree rows as all zeros."""
    degree = matrix.sum(dim=-1, keepdim=True)
    # clamp_min prevents division by zero; zero rows still remain exactly zero.
    return matrix / degree.clamp_min(torch.finfo(matrix.dtype).eps)


class DirectedMessagePassingLayer(nn.Module):
    """One residual layer with separate incoming/outgoing graph messages.

    For adjacency A where A[u, v] represents u -> v:
      * incoming[v] aggregates predecessor representations via A.T;
      * outgoing[u] aggregates successor representations via A.

    Each neighborhood is mean-normalized before its own learned projection.
    A separate self projection means graph self-loops are not required.
    """

    def __init__(self, hidden_channels: int, dropout: float) -> None:
        super().__init__()
        self.self_projection = nn.Linear(hidden_channels, hidden_channels)
        self.incoming_projection = nn.Linear(hidden_channels, hidden_channels)
        self.outgoing_projection = nn.Linear(hidden_channels, hidden_channels)
        self.normalization = nn.LayerNorm(hidden_channels)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        node_embeddings: Tensor,
        incoming_aggregation: Tensor,
        outgoing_aggregation: Tensor,
    ) -> Tensor:
        """Update ``[batch, nodes, hidden]`` node representations."""
        incoming_context = torch.matmul(incoming_aggregation, node_embeddings)
        outgoing_context = torch.matmul(outgoing_aggregation, node_embeddings)

        update = (
            self.self_projection(node_embeddings)
            + self.incoming_projection(incoming_context)
            + self.outgoing_projection(outgoing_context)
        )
        update = self.activation(self.normalization(update))
        return node_embeddings + self.dropout(update)


class GRUGNN(nn.Module):
    """GRU + directed graph message passing for root-cause service ranking.

    Parameters
    ----------
    adjacency:
        Directed adjacency matrix. ``adjacency[u, v] > 0`` means u calls v.
        For this project, pass the prepared ``adjacency.npy`` (shape 11 x 11).
    input_channels:
        Number of channels after concatenating telemetry and observation-mask
        channels. The current data has five telemetry channels, so this must be
        10 when using the documented forward interface.
    hidden_channels:
        GRU and graph hidden width. Default: 32.
    num_classes:
        Number of root-cause candidates. The current prepared dataset has five.
    dropout:
        Dropout probability applied after temporal pooling and graph updates.
    num_graph_layers:
        Number of directed message-passing layers. Default: 2.
    node_names:
        Node names in the same order as the rows/columns of ``adjacency``.
        Defaults to the prepared Online Boutique node order.
    class_node_names:
        Graph nodes to score, in output-label order. Defaults to the prepared
        RCAEval root-cause label order.

    Forward Inputs
    --------------
    x: ``[batch, time, nodes, features]``
        Finite, already-imputed and fold-normalized telemetry values. The model
        deliberately does not impute or normalize data.
    observation_mask: ``[batch, time, nodes, features]`` (torch.bool)
        True for originally observed values and False for missing/imputed or
        structurally unavailable features.

    Returns
    -------
    Tensor ``[batch, num_classes]`` containing raw, unnormalized class logits.
    Apply ``torch.nn.CrossEntropyLoss`` during training; do not softmax logits
    before passing them to that loss.
    """

    def __init__(
        self,
        adjacency: AdjacencyLike,
        input_channels: int = 10,
        hidden_channels: int = 32,
        num_classes: int = 5,
        dropout: float = 0.2,
        num_graph_layers: int = 2,
        node_names: Sequence[str] = DEFAULT_NODE_ORDER,
        class_node_names: Sequence[str] = DEFAULT_ROOT_CAUSE_ORDER,
    ) -> None:
        super().__init__()

        if not isinstance(input_channels, int) or input_channels <= 0:
            raise ValueError("input_channels must be a positive integer.")
        if not isinstance(hidden_channels, int) or hidden_channels <= 0:
            raise ValueError("hidden_channels must be a positive integer.")
        if not isinstance(num_classes, int) or num_classes <= 0:
            raise ValueError("num_classes must be a positive integer.")
        if not isinstance(num_graph_layers, int) or num_graph_layers <= 0:
            raise ValueError("num_graph_layers must be a positive integer.")
        if not isinstance(dropout, (int, float)) or not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the interval [0, 1).")

        try:
            adjacency_tensor = torch.as_tensor(adjacency, dtype=torch.float32)
        except (TypeError, ValueError, RuntimeError) as exc:
            raise TypeError("adjacency must be convertible to a numeric tensor.") from exc

        if adjacency_tensor.ndim != 2:
            raise ValueError(
                f"adjacency must be two-dimensional; got shape "
                f"{tuple(adjacency_tensor.shape)}."
            )
        if adjacency_tensor.shape[0] != adjacency_tensor.shape[1]:
            raise ValueError(
                f"adjacency must be square; got shape "
                f"{tuple(adjacency_tensor.shape)}."
            )
        if adjacency_tensor.shape[0] == 0:
            raise ValueError("adjacency must contain at least one node.")
        if not bool(torch.isfinite(adjacency_tensor).all()):
            raise ValueError("adjacency must contain only finite values.")
        if bool((adjacency_tensor < 0).any()):
            raise ValueError("adjacency weights must be non-negative.")
        if not bool((adjacency_tensor > 0).any()):
            raise ValueError("adjacency must contain at least one directed edge.")

        resolved_node_names = tuple(node_names)
        resolved_class_names = tuple(class_node_names)
        node_count = int(adjacency_tensor.shape[0])

        if len(resolved_node_names) != node_count:
            raise ValueError(
                "node_names length must match adjacency size: "
                f"{len(resolved_node_names)} != {node_count}."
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
        missing_classes = [
            name for name in resolved_class_names if name not in node_to_index
        ]
        if missing_classes:
            raise ValueError(
                "Every root-cause class must refer to a graph node; missing: "
                + ", ".join(missing_classes)
            )

        if input_channels % 2 != 0:
            raise ValueError(
                "input_channels must be even because forward concatenates "
                "telemetry and an equally sized observation mask."
            )

        adjacency_tensor = adjacency_tensor.detach().clone().contiguous()
        # A[u, v] is u -> v. The first matrix gives each node's predecessors;
        # the second gives each node's successors.
        incoming_aggregation = _row_normalize_nonzero(adjacency_tensor.transpose(0, 1))
        outgoing_aggregation = _row_normalize_nonzero(adjacency_tensor)
        class_indices = torch.tensor(
            [node_to_index[name] for name in resolved_class_names],
            dtype=torch.long,
        )

        # Buffers are non-optimizable graph constants, persisted in state_dict.
        self.register_buffer("adjacency", adjacency_tensor)
        self.register_buffer("incoming_aggregation", incoming_aggregation)
        self.register_buffer("outgoing_aggregation", outgoing_aggregation)
        self.register_buffer("root_cause_node_indices", class_indices)

        self.input_channels = input_channels
        self.telemetry_channels = input_channels // 2
        self.hidden_channels = hidden_channels
        self.num_classes = num_classes
        self.num_nodes = node_count
        self.node_names = resolved_node_names
        self.class_node_names = resolved_class_names
        self.dropout_probability = float(dropout)

        # The same temporal encoder is applied to every service/datastore node.
        self.temporal_encoder = nn.GRU(
            input_size=input_channels,
            hidden_size=hidden_channels,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )
        self.temporal_attention = nn.Linear(hidden_channels, 1, bias=False)
        self.temporal_dropout = nn.Dropout(float(dropout))

        self.graph_layers = nn.ModuleList(
            [
                DirectedMessagePassingLayer(hidden_channels, float(dropout))
                for _ in range(num_graph_layers)
            ]
        )

        # A shared scorer produces one scalar per node; only eligible root-cause
        # service nodes are selected for the returned class logits.
        classifier_width = max(hidden_channels // 2, 8)
        self.node_classifier = nn.Sequential(
            nn.Linear(hidden_channels, classifier_width),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(classifier_width, 1),
        )

    def forward(self, x: Tensor, observation_mask: Tensor) -> Tensor:
        """Encode telemetry and return root-cause logits.

        The forward pass is deterministic in ``eval()`` mode. The observation
        mask is concatenated as model input; it is not used to replace or
        re-impute values. Callers must pass the finite, preprocessed fold tensor.
        """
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
                f"x contains {x.shape[2]} nodes but adjacency contains "
                f"{self.num_nodes}."
            )
        if x.shape[3] != self.telemetry_channels:
            raise ValueError(
                "x feature count must equal input_channels / 2 because the "
                "mask is concatenated: expected "
                f"{self.telemetry_channels}, got {x.shape[3]}."
            )
        if observation_mask.device != x.device:
            raise ValueError("x and observation_mask must be on the same device.")
        if x.device != self.adjacency.device:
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

        # Fold nodes into the batch dimension so the GRU weights are shared
        # across all 11 nodes and all cases.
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
        node_embeddings = self.temporal_dropout(node_embeddings)
        node_embeddings = node_embeddings.reshape(
            batch_size, node_count, self.hidden_channels
        )

        for graph_layer in self.graph_layers:
            node_embeddings = graph_layer(
                node_embeddings,
                self.incoming_aggregation,
                self.outgoing_aggregation,
            )

        # [batch, nodes, 1] -> [batch, nodes] -> label-ordered classes.
        node_logits = self.node_classifier(node_embeddings).squeeze(-1)
        return node_logits.index_select(1, self.root_cause_node_indices)


__all__ = [
    "DEFAULT_NODE_ORDER",
    "DEFAULT_ROOT_CAUSE_ORDER",
    "DirectedMessagePassingLayer",
    "GRUGNN",
]
