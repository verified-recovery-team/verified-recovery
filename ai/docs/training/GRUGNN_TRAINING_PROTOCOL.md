# GRU-GNN training and evaluation protocol

## Objective

Train the `GRUGNN` model to rank the five eligible root-cause services from a
120-second, node-aligned Online Boutique telemetry window. The prepared RE2-OB
run contains 90 cases, six fault types, and three repetitions per
root-cause/fault-type pair. Each case has 11 graph nodes and five telemetry
channels; Redis latency/workload channels are structurally unavailable.

This is **window-based/offline diagnosis**. The windows span injection -60 s
through injection +59 s, so the model uses post-injection evidence. Results
must not be presented as detection before post-injection measurements exist.

## Outer evaluation: leave one repetition out

The prepared data contains three outer folds:

- Fold 1 trains on repetitions 2 and 3, tests on repetition 1.
- Fold 2 trains on repetitions 1 and 3, tests on repetition 2.
- Fold 3 trains on repetitions 1 and 2, tests on repetition 3.

Each test fold contains 30 cases (six per root-cause class); each outer
training fold contains 60 cases (12 per class). Every case is tested exactly
once across the three outer folds.

## Inner epoch selection

Each outer training fold contains exactly two repetitions. Both directions
are used for inner validation:

1. Train on one repetition (30 cases), validate on the other (30 cases).
2. Reverse the roles.
3. For each direction, fit imputation medians, means, and standard deviations
   using only that direction's 30 training cases. Interpolate missing points
   within each individual sequence, and apply the training-only statistics to
   its validation cases.
4. Train for the configured maximum number of epochs and record validation
   cross-entropy after every epoch.
5. Select the epoch count with the lowest arithmetic mean validation loss
   across the two directions.

The inner code intentionally starts from `X_raw.npy`; it does not use the
already outer-normalized tensors for inner validation. This prevents validation
repetitions from contributing to inner preprocessing statistics.

## Final outer-fold fit

After selecting an epoch count, initialize a fresh GRU-GNN and train it on all
60 outer-training cases for exactly that many epochs. The existing prepared
`fold_N/X_train.npy` and `X_test.npy` were normalized using outer-training
cases only. Evaluate the fresh model once on the untouched 30-case outer test
repetition.

No early stopping, hyperparameter search, or model selection is performed on
the outer test fold. Hyperparameters are fixed by the runner defaults and
stored in the run metadata.

## Optimization defaults

| Setting | Default |
|---|---:|
| Hidden channels | 32 |
| Directed message-passing layers | 2 |
| Dropout | 0.20 |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Batch size | 8 |
| Maximum inner epochs | 80 |
| Gradient norm clip | 1.0 |
| Seed | 20261222 |

These are initial, predeclared experimental settings, not hyperparameters
claimed to be optimal. The training labels are balanced, so the primary loss
is unweighted cross-entropy.

## Reported metrics

Per outer fold and pooled across all out-of-fold predictions:

- Top-1 accuracy.
- Top-3 accuracy (whether the correct service appears among the three highest
  ranked classes).
- Mean reciprocal rank and mean true-class rank.
- Macro precision, macro recall, macro F1, and per-class scores.
- Confusion matrix.
- A majority-class baseline. Since the prepared folds are balanced, its
  expected top-1 accuracy is 20%.

Macro F1 is the unweighted mean of the class-wise F1 scores. It gives each
root-cause service equal weight and is reported alongside accuracy, not as a
replacement for the confusion matrix.

## Artifacts and provenance

Run products are written to `ai/data/experiments/gru_gnn/<UTC-run-id>/`, which
is under the repository's ignored `/ai/data/` tree. The runner records:

- CLI configuration, Python/NumPy/PyTorch versions, device, seed, and Git SHA.
- SHA-256 hashes of the input arrays and fold manifests.
- Inner split and epoch-selection histories.
- Final training histories and fold checkpoints.
- Per-fold and pooled metrics, confusion matrices, and out-of-fold
  predictions.

The input dataset is read-only. No source or prepared dataset files are
modified by the runner.

## Reproducibility limits

The script seeds Python, NumPy, and PyTorch and requests deterministic
algorithms. PyTorch explicitly cautions that exact reproducibility is not
guaranteed across releases, platforms, or CPU/GPU executions. Run comparisons
on the same device class and software environment where possible, and retain
the recorded metadata.

## Evidence and design references

- RCAEval benchmark record: <https://zenodo.org/records/14590730>.
- PyTorch GRU API: <https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html>.
- PyTorch AdamW API: <https://docs.pytorch.org/docs/main/generated/torch.optim.AdamW.html>.
- PyTorch CrossEntropyLoss API: <https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html>.
- PyTorch reproducibility notes: <https://docs.pytorch.org/docs/2.16/notes/randomness.html>.
- Scikit-learn nested cross-validation example (explains the bias from using
  the same data for tuning and evaluation):
  <https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html>.
- Macro F1 definition: <https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html>.
