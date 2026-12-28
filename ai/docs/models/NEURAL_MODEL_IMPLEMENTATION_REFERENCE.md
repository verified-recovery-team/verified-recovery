# Verified Recovery — neural model implementation reference

**Purpose:** Source-level reference for the three 2026 model variants used or evaluated in the Online Boutique root-cause ranking experiments.\
**Source basis:** The exact terminal output of the local `ai/models/gru_gnn.py` and `ai/models/gru_only.py` files supplied during the documentation review, together with `ai/models/gru_gnn_masked.py` from the source bundle. The local repository remains authoritative for the complete current source files.

---

## 1. Shared task and tensor contract

All three variants solve the same five-class service-ranking problem. For each incident window, they receive telemetry for the ordered 11-node Online Boutique graph and produce one raw logit per eligible root-cause service, in this order:

1. `checkoutservice`
2. `currencyservice`
3. `emailservice`
4. `productcatalogservice`
5. `recommendationservice`

The graph/input node order is:

1. `adservice`
2. `cartservice`
3. `checkoutservice`
4. `currencyservice`
5. `emailservice`
6. `frontend`
7. `paymentservice`
8. `productcatalogservice`
9. `recommendationservice`
10. `shippingservice`
11. `redis-cart`

For the 2026 Online Boutique preparation, the five telemetry features are `cpu`, `mem`, `latency_50`, `latency_90`, and `workload`.

### 1.1 Forward input

The model-facing tensors are:

- `x`: floating-point tensor `[B, T, N, F]`, where `F=5` for the current dataset;
- `observation_mask`: Boolean tensor with exactly the same shape; `True` means the original telemetry value was observed, while `False` means missing, imputed, or structurally unavailable.

The values must already be imputed/normalized by the fold-specific preprocessing pipeline and must be finite. The neural modules do not fit imputation or normalization statistics. The mask is passed separately and is converted to the model parameter dtype for concatenation with the values.

`input_channels` denotes the concatenated width, not the raw telemetry width. With five values and five mask channels, the default is `input_channels=10`; `telemetry_channels=input_channels // 2=5`.

### 1.2 Shared per-node temporal encoding

For each model, the node axis is folded into the batch axis, keeping a shared encoder while processing each node's sequence separately:

- values `[B,T,N,F]` are permuted to `[B,N,T,F]` and reshaped to `[B*N,T,F]`;
- masks follow the same transform;
- values and masks are concatenated to `[B*N,T,2F]`.

A one-layer, unidirectional `torch.nn.GRU` with `batch_first=True` and hidden width 32 encodes each node sequence. The same GRU parameters are shared across all nodes and cases.

### 1.3 Learned temporal attention

The GRU returns hidden states `h[t]` for each timestep. A bias-free linear layer maps each hidden state to one scalar attention score. Softmax is applied over the time dimension; the node embedding is the weighted sum of the hidden states:

\[
 e_t = w^\top h_t, \qquad
 \alpha_t = \operatorname{softmax}_t(e_t), \qquad
 z = \sum_t \alpha_t h_t.
\]

Dropout is applied to the pooled node embeddings. The result is reshaped to `[B,N,H]` where `H=32` for the default model.

---

## 2. `GRUGNN`: static directed graph model

**Source:** `ai/models/gru_gnn.py`\
**Class:** `GRUGNN`\
**Default configuration:** `input_channels=10`, `hidden_channels=32`, `num_classes=5`, `dropout=0.2`, `num_graph_layers=2`.

### 2.1 Directed adjacency convention

The adjacency matrix `A` is square, nonnegative and finite. `A[u,v] > 0` means service/node `u` calls or depends on node `v`. The graph has 11 nodes and 15 directed edges for the prepared Online Boutique topology.

The constructor computes two separate row-normalized matrices:

- incoming aggregation: row-normalize `A.T`; row `v` aggregates predecessor nodes `u` that point to `v`;
- outgoing aggregation: row-normalize `A`; row `u` aggregates successor nodes `v` reached from `u`.

A zero-degree row remains all zeros. The implementation does not add graph self-loops; self-information has its own learned projection.

The adjacency, incoming aggregation, outgoing aggregation, and root-cause node indices are registered PyTorch buffers. They are not trainable parameters, move with the model between devices, and are included in the model `state_dict`.

### 2.2 Directed message-passing layer

Each `DirectedMessagePassingLayer` has three independent learned linear projections:

- self projection;
- incoming-neighbour projection;
- outgoing-neighbour projection.

For node embedding matrix `Z`, incoming aggregation `A_in`, and outgoing aggregation `A_out`, the layer calculates:

\[
 C_{in}=A_{in}Z, \qquad C_{out}=A_{out}Z,
\]

\[
 U=W_{self}Z+W_{in}C_{in}+W_{out}C_{out},
\]

\[
 Z'=Z+\operatorname{Dropout}(\operatorname{GELU}(\operatorname{LayerNorm}(U))).
\]

The residual connection preserves the previous node representation while the projections add self, predecessor and successor context. Two such layers are used by default.

### 2.3 Node scoring and output

A single node-scoring MLP is shared across all 11 graph nodes:

- `Linear(32,16)`;
- GELU;
- dropout;
- `Linear(16,1)`.

The default classifier width is `max(hidden_channels // 2, 8)`, which is 16 at hidden width 32. The MLP produces one score per node. The forward method selects the five configured candidate node indices, in the root-cause label order above, and returns `[B,5]` raw logits. It does not apply softmax. The training objective uses `torch.nn.CrossEntropyLoss` on these logits.

### 2.4 Parameter count

The default `GRUGNN` has **11,265 trainable parameters**. The count can be decomposed as:

| Component | Parameters |
|---|---:|
| GRU (`input=10`, `hidden=32`) | 4,224 |
| Temporal attention (`32 -> 1`, no bias) | 32 |
| Two directed graph layers | 6,464 |
| Shared node classifier (`32 -> 16 -> 1`) | 545 |
| **Total** | **11,265** |

The registered graph/index buffers are not included in the trainable parameter count.

### 2.5 Input and constructor validation

The constructor validates positive channel/hidden/class/layer sizes, dropout in `[0,1)`, square finite nonnegative adjacency with at least one positive edge, node-name length and uniqueness, class-name length and uniqueness, and that every root-cause class maps to a graph node. `input_channels` must be positive and even.

The forward method validates tensor types, ranks, floating-point values, Boolean mask, exact matching shapes, positive batch/time dimensions, node/feature counts, common device placement, model/input device agreement, and finite preprocessed `x`. The caller is responsible for imputation before model invocation.

---

## 3. `MaskedGRUGNN`: per-sample node/edge availability masking

**Source:** `ai/models/gru_gnn_masked.py`\
**Class:** `MaskedGRUGNN(GRUGNN)`\
**Relationship:** Subclass of `GRUGNN`; it reuses the temporal encoder, temporal attention, graph layers and node classifier. It adds no trainable layers and preserves the base checkpoint parameter layout.

### 3.1 Node-availability rule

A node is available in a sample when at least one telemetry feature was truly observed at any timestep:

\[
 v_{b,n}=\bigvee_{t,f} M_{b,t,n,f}.
\]

This is derived from the Boolean source observation mask, not from the imputed numeric values.

Every root-cause candidate node must be available in every sample. If any candidate is completely unobserved, the forward method raises a `ValueError` instead of assigning an arbitrary score to a candidate without evidence.

### 3.2 Per-sample graph construction

For each sample, an edge remains active only when both its source and destination nodes are available:

\[
 A_b[u,v]=A[u,v]\,v_{b,u}\,v_{b,v}.
\]

The implementation creates separate row-normalized incoming and outgoing aggregations from each sample's masked adjacency. Zero-degree rows remain zero. This prevents a missing node from sending or receiving messages through incident edges.

### 3.3 Forward-pass differences from static `GRUGNN`

After the shared temporal encoding and attention pooling, `MaskedGRUGNN`:

1. derives `[B,N]` node availability from the observation mask;
2. checks that all five root-cause candidates are available;
3. zeros embeddings of unavailable nodes before message passing;
4. creates per-sample incoming/outgoing graph aggregation matrices;
5. applies the inherited graph layers with those sample-specific matrices;
6. re-applies the node-availability mask after every graph layer, preventing LayerNorm/projection biases from recreating nonzero embeddings for unavailable nodes;
7. scores nodes with the inherited shared classifier and returns the five root-cause logits.

The measured default model has the same **11,265 trainable parameters** and state-dict structure as `GRUGNN`. The dynamic mask changes the forward computation/graph connectivity, not the set of trainable layers.

### 3.4 Redis implication in the 2026 dataset

The 2026 dataset has no observed telemetry for the `redis-cart` node, so this node is unavailable in each sample under the defined rule. The graph audit found that Redis has no outgoing edges and one incoming edge from `cartservice`. This topology can explain why disabling its incoming message path has only a small impact in this particular graph. It does not prove that missing-node masking is generally unnecessary.

---

## 4. `GRUOnly`: graph-removal baseline

**Source:** `ai/models/gru_only.py`\
**Class:** `GRUOnly`\
**Purpose:** Remove all graph communication while retaining a comparable shared temporal encoder and node scorer.

`GRUOnly` reuses the same conceptual temporal path as `GRUGNN`:

- one shared, one-layer, unidirectional GRU across nodes;
- the same learned scalar temporal attention and weighted pooling;
- dropout after temporal pooling;
- a shared node-scoring MLP;
- selection of the same five root-cause node indices in the same output order.

It has **no adjacency argument**, no adjacency buffers, no message-passing layers and no inter-node communication. Each service's telemetry sequence is encoded independently, although the GRU and classifier weights are shared across nodes. The Boolean observation mask is still concatenated with telemetry values as input channels; however, unlike `MaskedGRUGNN`, `GRUOnly` does not use node availability to remove graph edges because it has no graph.

The model supports an optional explicit `classifier_width`; absent an override it uses `max(hidden_channels // 2, 8)`. This parameter allows a larger hidden width to bring the graph-free baseline's total trainable parameter count close to the graph model.

| Variant | Hidden width | Classifier width | Trainable parameters |
|---|---:|---:|---:|
| Standard `GRUOnly` | 32 | 16 (default) | 4,801 |
| Parameter-matched `GRUOnly` | 53 | 16 (explicit) | 11,269 |
| `GRUGNN` / `MaskedGRUGNN` | 32 | 16 | 11,265 |

The matched model has four more parameters than the graph model (approximately 0.0355% difference). Matching the total parameter count does not make the architectures functionally equivalent: the matched GRU allocates additional capacity to its temporal encoder rather than to directed graph message passing.

---

## 5. Architectural comparison

| Property | `GRUGNN` | `MaskedGRUGNN` | `GRUOnly` |
|---|---|---|---|
| Shared per-node GRU | Yes | Yes, inherited | Yes |
| Learned temporal attention | Yes | Yes, inherited | Yes |
| Observation-mask channels concatenated | Yes | Yes | Yes |
| Static adjacency | Yes | Yes, as base topology | No |
| Per-sample availability masking | No | Yes | No graph to mask |
| Directed incoming/outgoing message passing | Yes | Yes, on active edges | No |
| Shared node classifier | Yes | Yes, inherited | Yes |
| Five root-cause logits | Yes | Yes | Yes |
| Default/compared parameter count | 11,265 | 11,265 | 4,801; matched variant 11,269 |

Interpretation of the experiment names:

- **Graph removal:** compare `MaskedGRUGNN` with standard and parameter-matched `GRUOnly` to assess whether inter-node graph aggregation adds useful information over independent service sequences.
- **Dynamic missing-node masking:** compare `MaskedGRUGNN` and `GRUGNN` to assess the forward-time effect of suppressing unavailable nodes/edges. The completed 2026 comparison reused the same trained MaskedGRUGNN weights in both model classes and is an inference-time ablation, not separately trained static-GNN evaluation.

---

## 6. Training boundary and runtime responsibility

The model classes implement neural computation and input validation. They do not load datasets, construct training folds, fit preprocessing statistics, choose epochs, optimize weights, or save checkpoints. Those responsibilities are implemented in the training runners, notably:

- `ai/scripts/training/train_gru_gnn_masked_2026.py`;
- `ai/scripts/training/train_gru_gnn_standard_2026.py`;
- `ai/scripts/training/train_gru_baselines_2026.py`;
- earlier RE2-OB runners `ai/scripts/training/train_gru_gnn.py` and `ai/scripts/training/train_gru_only.py`.

The forward methods return raw class logits; the training/evaluation pipeline owns loss calculation, optimization, device selection, fold-specific preprocessing, checkpointing and metric calculation.

---

## 7. Test coverage recorded for the masked implementation

`ai/tests/test_gru_gnn_masked.py` covers:

- agreement between masked and base graph models when all nodes are available;
- disabling the Redis incident edge when Redis is unavailable;
- invariance of logits to arbitrary numeric values placed in unobserved Redis telemetry;
- different Redis availability patterns within a batch;
- explicit rejection of an unavailable root-cause candidate;
- compatibility of base/masked checkpoint parameter layout;
- finite gradients through backward propagation.

The presence of a test module is evidence of test coverage design. A specific test-pass claim should be tied to an actual captured test run, not inferred from the file's existence.

## 8. Source files to retain

- `ai/models/gru_gnn.py` — static directed graph base model;
- `ai/models/gru_gnn_masked.py` — dynamic node/edge masking subclass;
- `ai/models/gru_only.py` — graph-free temporal baseline;
- `ai/tests/test_gru_gnn_masked.py` — masking-specific tests.

The full local files should be preserved in the repository and included in future reproducibility/source archives. The first documentation archive did not contain the first and third files; their exact terminal contents were subsequently supplied for this source-level documentation update.
