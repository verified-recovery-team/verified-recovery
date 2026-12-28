# GRU-only ablation protocol

## Research question

Does directed graph message passing improve root-cause service ranking beyond
per-service temporal telemetry modeling?

The primary comparison is between:

- **GRU-GNN:** shared per-node GRU, learned temporal attention, directed
  incoming/outgoing message passing, and a shared node classifier.
- **GRU-only:** the same shared per-node GRU, learned temporal attention,
  temporal pooling, dropout, and shared node classifier, with all graph
  message passing removed.

The GRU-only model receives no adjacency matrix. It processes each node's
telemetry sequence independently. Therefore, the score for a candidate root
service is based on that service node's own telemetry sequence; other nodes do
not send it information.

## Controlled variables

The ablation runner reuses the existing `train_gru_gnn.py` implementation for:

- prepared-data validation and the same 90 case IDs;
- the same three leave-one-repetition-out outer folds;
- the same two-direction inner grouped validation within each outer fold;
- inner-split imputation and normalization fitted on inner-training cases only;
- the same epoch-selection rule: minimum mean inner validation cross-entropy;
- fresh outer-fold initialization and refitting on all 60 outer-training cases;
- AdamW, cross-entropy, batch size, learning rate, weight decay, gradient
  clipping, maximum epochs, dropout, hidden width, deterministic settings,
  device, and seed schedule;
- the same out-of-fold metrics, predictions, checkpoints, and input hashes.

The only intended model change is removal of graph aggregation layers and
adjacency-dependent model state. The GRU-only run has fewer trainable parameters; that is an inherent
consequence of removing the graph layers. At the original settings (32 hidden
channels, two graph layers), the GRU-only model has 4,801 trainable parameters,
compared with 11,265 in the GRU-GNN (about 57.4% fewer). Consequently, this is a
straight graph-layer removal ablation, not a parameter-count-matched control.
A positive GRU-GNN result would be consistent with a benefit from graph
message passing, but this comparison alone cannot fully separate graph
inductive bias from the added capacity of the removed layers.

## Dataset and evaluation scope

The prepared RCAEval RE2-OB subset contains 90 cases, five root-cause classes,
six fault types, and three repetitions per root-cause/fault-type pair. Each
outer fold holds out one complete repetition (30 cases) and trains on the other
two (60 cases). Every case appears in exactly one outer test fold.

The input window spans injection -60 seconds through injection +59 seconds.
This is window-based/offline diagnosis using post-injection telemetry, not
pre-injection prediction or online diagnosis before post-injection evidence is
available.

Because there are only three repetitions from one application benchmark, the
comparison estimates performance on held-out repetitions of these benchmark
scenarios. It does not establish generalization to unseen applications,
unseen root-cause classes, or unseen fault types.

## Run procedure

First run the unit tests and the runner dry-run. Only after both pass, execute
the full three-fold run with the same settings as the GRU-GNN experiment.

The default output root is:

`ai/data/experiments/gru_only/<UTC-run-id>/`

This is under the ignored `ai/data/` directory. The original GRU-GNN results
remain under `ai/data/experiments/gru_gnn/` and are not changed.

## Comparison and reporting

Compare pooled out-of-fold results and per-fold results side by side. At a
minimum report top-1 accuracy, macro-F1, top-3 accuracy, mean reciprocal rank,
per-class precision/recall/F1, and confusion matrices. Also inspect performance
by fault type and the selected epoch count in each fold.

A graph contribution is supported only if GRU-GNN performs better than
GRU-only under this matched protocol. A single 90-case run is a preliminary
ablation, not a high-powered statistical comparison. Preserve all per-case
out-of-fold predictions so paired error analysis can be performed.

## Artifact provenance

The ablation runner records the Git revision, software versions, settings,
input SHA-256 hashes, inner split histories, selected epoch counts, outer
training histories, fold checkpoints, per-fold metrics, and pooled metrics.
The run configuration explicitly identifies `GRUOnly`, zero graph layers, and
that adjacency is not used by the model.
