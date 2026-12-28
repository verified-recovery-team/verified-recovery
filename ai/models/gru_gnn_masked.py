"""GRU-GNN with per-sample dynamic node and edge availability masking.

The original GRUGNN remains unchanged. This subclass preserves its trainable
parameters and checkpoint layout while preventing completely unobserved nodes
from contributing to graph message passing.
"""

from __future__ import annotations

import torch
from torch import Tensor

try:
    from .gru_gnn import GRUGNN, _row_normalize_nonzero
except ImportError:
    from gru_gnn import GRUGNN, _row_normalize_nonzero


def build_masked_aggregations(
    adjacency: Tensor,
    node_available: Tensor,
) -> tuple[Tensor, Tensor]:
    """Build per-sample incoming/outgoing adjacency aggregations.

    Args:
        adjacency: Static directed adjacency [nodes, nodes].
            adjacency[u, v] represents the edge u -> v.
        node_available: Boolean availability [batch, nodes].

    Returns:
        incoming: Row-normalized incoming aggregation [batch, nodes, nodes].
        outgoing: Row-normalized outgoing aggregation [batch, nodes, nodes].

    An edge is active only when both its source and target are available.
    Zero-degree rows remain zero.
    """
    if not isinstance(adjacency, Tensor):
        raise TypeError("adjacency must be a torch.Tensor.")
    if not isinstance(node_available, Tensor):
        raise TypeError("node_available must be a torch.Tensor.")

    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("adjacency must be a square [nodes, nodes] matrix.")
    if not adjacency.is_floating_point():
        raise TypeError("adjacency must have a floating-point dtype.")
    if not bool(torch.isfinite(adjacency).all()):
        raise ValueError("adjacency must contain only finite values.")
    if bool((adjacency < 0).any()):
        raise ValueError("adjacency weights must be non-negative.")

    if node_available.ndim != 2:
        raise ValueError("node_available must have shape [batch, nodes].")
    if node_available.dtype != torch.bool:
        raise TypeError("node_available must have dtype torch.bool.")
    if node_available.shape[0] <= 0:
        raise ValueError("node_available batch size must be positive.")
    if node_available.shape[1] != adjacency.shape[0]:
        raise ValueError(
            "node_available node count must match adjacency: "
            f"{node_available.shape[1]} != {adjacency.shape[0]}."
        )
    if node_available.device != adjacency.device:
        raise ValueError("adjacency and node_available must be on the same device.")

    # Both endpoints must be available for an edge to participate.
    active_edges = (
        node_available.unsqueeze(2) & node_available.unsqueeze(1)
    )
    masked_adjacency = (
        adjacency.unsqueeze(0) * active_edges.to(dtype=adjacency.dtype)
    )

    incoming = _row_normalize_nonzero(
        masked_adjacency.transpose(1, 2)
    )
    outgoing = _row_normalize_nonzero(masked_adjacency)

    return incoming, outgoing


class MaskedGRUGNN(GRUGNN):
    """GRU-GNN with dynamic graph masking derived from observation_mask.

    A node is available in a sample when at least one of its telemetry
    observations is genuinely observed somewhere in that sample.

    Missing nodes:
      * have their temporal embeddings zeroed before message passing;
      * have all incident graph edges disabled for that sample;
      * remain zero after every graph layer.

    Root-cause candidate nodes must be available. Otherwise forward raises
    rather than silently scoring a candidate without telemetry.
    """

    def forward(self, x: Tensor, observation_mask: Tensor) -> Tensor:
        """Return root-cause logits using per-sample graph availability."""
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
            raise TypeError(
                f"x must have a floating-point dtype; got {x.dtype}."
            )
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
                "x feature count must equal input_channels / 2: expected "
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

        # A node is active if any feature is observed at any timestep.
        node_available = observation_mask.any(dim=1).any(dim=-1)

        # A root-cause candidate without any observations cannot be scored
        # defensibly. Fail explicitly rather than return an arbitrary logit.
        candidate_available = node_available.index_select(
            1, self.root_cause_node_indices
        )
        if not bool(candidate_available.all()):
            unavailable = torch.nonzero(
                ~candidate_available, as_tuple=False
            ).detach().cpu().tolist()
            details = [
                (sample_index, self.class_node_names[class_index])
                for sample_index, class_index in unavailable
            ]
            raise ValueError(
                "Every root-cause candidate must have at least one observed "
                f"telemetry value in each sample; unavailable candidates: {details}."
            )

        parameter_dtype = self.temporal_encoder.weight_ih_l0.dtype
        values = x.to(dtype=parameter_dtype)
        observed = observation_mask.to(dtype=parameter_dtype)

        # Same shared temporal encoder and pooling architecture as GRUGNN.
        node_values = values.permute(0, 2, 1, 3).reshape(
            batch_size * node_count, time_steps, feature_count
        )
        node_masks = observed.permute(0, 2, 1, 3).reshape(
            batch_size * node_count, time_steps, feature_count
        )
        temporal_input = torch.cat((node_values, node_masks), dim=-1)

        temporal_states, _ = self.temporal_encoder(temporal_input)
        attention_weights = torch.softmax(
            self.temporal_attention(temporal_states).squeeze(-1),
            dim=1,
        )
        node_embeddings = torch.sum(
            temporal_states * attention_weights.unsqueeze(-1),
            dim=1,
        )
        node_embeddings = self.temporal_dropout(node_embeddings)
        node_embeddings = node_embeddings.reshape(
            batch_size, node_count, self.hidden_channels
        )

        active_scale = node_available.to(
            dtype=node_embeddings.dtype
        ).unsqueeze(-1)

        # Do not allow the temporal encoder to create an embedding for a
        # completely unobserved node that could influence another node.
        node_embeddings = node_embeddings * active_scale

        incoming, outgoing = build_masked_aggregations(
            self.adjacency,
            node_available,
        )

        for graph_layer in self.graph_layers:
            node_embeddings = graph_layer(
                node_embeddings,
                incoming,
                outgoing,
            )
            # LayerNorm/projection biases can create nonzero outputs for
            # unavailable nodes, so enforce the mask after every layer.
            node_embeddings = node_embeddings * active_scale

        node_logits = self.node_classifier(node_embeddings).squeeze(-1)
        return node_logits.index_select(1, self.root_cause_node_indices)


__all__ = [
    "MaskedGRUGNN",
    "build_masked_aggregations",
]
