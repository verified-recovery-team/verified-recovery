# Parameter-matched GRU-only comparison protocol

## Research question

Does the directed dependency-graph message-passing component improve root-cause
service ranking when the graph-free temporal baseline has approximately the
same number of trainable parameters?

This comparison supplements, and does not replace, the original graph-removal
ablation. The original 4,801-parameter GRU-only experiments remain valid as a
small-model baseline and are not overwritten.

## Parameter budget

The reference GRU-GNN uses:

- GRU hidden width: 32
- node-classifier hidden width: 16
- directed graph-message-passing layers: 2
- trainable parameters: 11,265

The matched graph-free GRU uses:

- GRU hidden width: 53
- node-classifier hidden width: 16
- graph-message-passing layers: 0
- trainable parameters: 11,269

The difference is 4 parameters, or approximately 0.0355% of the GRU-GNN
parameter count. The count is measured from trainable PyTorch parameters;
non-trainable class-index buffers are excluded.

The larger GRU hidden width reallocates the parameter budget to temporal
encoding instead of graph aggregation. It is therefore a parameter-count-
matched comparison, not an architecture-identical comparison. It tests whether
the graph model is more effective than a graph-free temporal model with nearly
the same total number of trainable parameters. It does not make the location or
functional role of those parameters identical.

## Controlled protocol

Reuse the existing nested grouped repetition cross-validation runner. Keep
unchanged:

- RCAEval RE2-OB prepared dataset and all 90 case IDs;
- the same three leave-one-repetition-out outer folds;
- both directions of inner grouped validation in each outer fold;
- train-only inner preprocessing and the existing epoch-selection rule;
- outer-fold refit and one-time held-out-repetition evaluation;
- AdamW, cross-entropy, batch size 8, learning rate 0.001, weight decay
  0.0001, dropout 0.2, gradient clipping 1.0, 160 maximum epochs, CPU/device
  choice, deterministic setting, and four threads;
- the five seeds: 20261222, 17, 42, 123, and 2027.

The existing GRU-GNN five-seed runs are the graph-model comparison group. The
new runs use the GRU-only model with `--hidden-channels 53 --classifier-width
16`. Each matched run is written to a new UTC-stamped directory under
`ai/data/experiments/gru_only_parameter_matched/`.

## Metrics and analysis

Report for each seed and averaged across seeds:

- top-1 accuracy;
- macro-F1;
- top-3 accuracy;
- mean reciprocal rank;
- per-fold and per-class results;
- sample standard deviation across the five seeds;
- paired per-case error differences for each seed.

Do not treat five seeds as five independent datasets. All five runs reuse the
same 90 benchmark cases and the same outer folds. They estimate sensitivity to
model initialization/training randomness on this benchmark.

## Scope and limitations

The evaluation uses 120-second telemetry windows from injection -60 seconds
through injection +59 seconds. It is offline/window-based diagnosis that
includes post-injection measurements, not proof of real-time diagnosis before
post-injection evidence exists.

The dataset contains 90 cases from one application benchmark, five root-cause
classes, six fault types, and three repetitions per root-cause/fault-type pair.
The experiment does not establish generalization to unseen applications,
root-cause classes, or fault types.

Parameter-count matching reduces the confound caused by the original GRU-only
model having substantially fewer parameters. It cannot make the architectures
identical: the GRU-only model allocates more parameters to temporal recurrence,
whereas GRU-GNN allocates more to graph message passing. Computational cost and
optimization dynamics may also differ.
