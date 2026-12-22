# GRU-GNN design note

## Scope

`gru_gnn.py` implements only the neural model. It intentionally does not load
RCAEval files, impute values, normalize data, split folds, train, or evaluate.
Those responsibilities remain in the existing dataset-preparation and future
training/evaluation scripts.

## Verified input contract for the current local preparation run

The preparation summary provided for this repository reports:

- 90 RE2-OB cases.
- 120 observations per case (injection -60 s through injection +59 s).
- 11 graph nodes and 15 directed edges.
- 5 telemetry channels per node: CPU, memory, p50 latency, p90 latency,
  workload.
- The Redis datastore node has CPU and memory only; latency and workload are
  structurally unavailable.
- The prepared tensor is `[case, time, node, feature] = [90, 120, 11, 5]`.
- The root-cause class mapping is checkoutservice=0, currencyservice=1,
  emailservice=2, productcatalogservice=3, recommendationservice=4.
- Each fold has 60 training and 30 held-out cases, leaving one repetition out.
- The fold arrays are imputed and normalized using training-fold statistics;
  their observation masks preserve which values were originally observed.

The model therefore receives `x=[B,T,N,5]` and a Boolean mask with the same
shape. It concatenates values and mask flags internally, so `input_channels=10`.
The input values must already be finite, imputed, and normalized by the
preparation pipeline.

## Architecture

1. Shared unidirectional PyTorch GRU over the time axis, applied to each node
   sequence by folding `batch * nodes` into the GRU batch dimension.
2. Learned scalar temporal attention over the GRU output sequence, producing
   one embedding per node.
3. Two residual directed message-passing layers. For adjacency `A` where
   `A[u,v] > 0` denotes `u -> v`, the incoming message uses row-normalized
   `A.T` and the outgoing message uses row-normalized `A`. Separate learned
   projections preserve the two dependency directions.
4. Shared scalar node scorer; logits are selected in the exact five-class
   order above.

The adjacency matrices and root-cause node indices are registered PyTorch
buffers. They are not optimizer parameters and are persisted in `state_dict`.

## Why these components

- PyTorch's GRU supports batch-first sequence tensors and returns a hidden
  representation for every sequence step, which permits attention pooling over
  the full 120-second window. See the
  [PyTorch GRU API](https://docs.pytorch.org/docs/2.16/generated/torch.nn.GRU.html).
- GraphSAGE established learnable neighborhood aggregation from node features
  as a general graph-representation approach. This implementation uses a
  compact, explicit directed variant because the prepared dependency graph is
  small and edge direction has operational meaning. It does not claim to be a
  reproduction of GraphSAGE. See
  [Hamilton et al., NeurIPS 2017](https://proceedings.neurips.cc/paper/2017/hash/5dd9db5e-Abstract.html).
- PyTorch buffers are intended for module state that is not a trainable
  parameter and, when persistent, are included in the module `state_dict`.
  See the
  [PyTorch Module API](https://docs.pytorch.org/docs/2.16/generated/torch.nn.Module.html).
- RCAEval documents RE2-OB as 90 cases with six fault types and metrics,
  logs, and traces. This implementation consumes the already prepared metric
  windows; it does not ingest logs or traces. See the
  [RCAEval benchmark repository](https://github.com/phamquiluan/RCAEval).
- Google's Online Boutique reference describes the application as a gRPC-based
  microservices demo. The exact 11-node / 15-edge graph used by this model is
  the graph generated and checked in this project's preparation pipeline.
  See the
  [GoogleCloudPlatform microservices-demo repository](https://github.com/GoogleCloudPlatform/microservices-demo).

## Important evaluation boundary

The current prepared windows include 60 seconds before and 60 seconds from the
injection time onward. This model pools the whole supplied window. It is
therefore a window-based/offline root-cause diagnosis model, not a claim of
pre-injection prediction or strictly online diagnosis at the injection second.

## Local checks

Run from the repository root:

```bash
PYTHON="$HOME/.cache/verified-recovery/rcaeval-audit-venv/bin/python"
"$PYTHON" -m unittest discover -s ai/tests -p 'test_gru_gnn.py' -v
```

The tests cover output shape and finiteness, observation-mask influence,
directed edge orientation, root-cause ordering, finite backward gradients,
checkpoint buffers, input validation, and (when the ignored prepared data is
present) a real-fold integration smoke test and basic dataset-contract checks.
No model training is performed by the tests.
