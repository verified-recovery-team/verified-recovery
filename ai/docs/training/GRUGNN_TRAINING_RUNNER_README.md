# GRU-GNN training runner bundle

This bundle adds a leakage-aware grouped training/evaluation runner for the
existing `ai/models/gru_gnn.py` implementation.

## Files

- `ai/scripts/training/train_gru_gnn.py`: training, inner epoch selection,
  outer evaluation, metrics, checkpointing, and provenance.
- `ai/tests/test_train_gru_gnn.py`: unit tests plus an integration test that
  runs automatically when the ignored local prepared data is present.
- `ai/docs/training/GRUGNN_TRAINING_PROTOCOL.md`: protocol and artifact
  documentation.

## Installation

Extract at the repository root so the `ai/` directory merges with the existing
project structure.

## First verify only

```bash
PYTHON="$HOME/.cache/verified-recovery/rcaeval-audit-venv/bin/python"
"$PYTHON" ai/scripts/training/train_gru_gnn.py --dry-run
"$PYTHON" -m unittest discover -s ai/tests -p 'test_train_gru_gnn.py' -v
```

The dry run validates the actual prepared dataset, outer folds, and inner
training-only preprocessing. It does not train or write outputs.

## Training

After the dry run and tests pass:

```bash
PYTHON="$HOME/.cache/verified-recovery/rcaeval-audit-venv/bin/python"
"$PYTHON" ai/scripts/training/train_gru_gnn.py --device cpu
```

By default, outputs are written under the ignored local directory
`ai/data/experiments/gru_gnn/`. The input dataset is not modified.

The default protocol trains each outer fold with a repetition-grouped inner
validation procedure, selects epoch count from mean inner validation loss,
refits on all 60 outer-training cases, and evaluates the untouched 30-case
outer test repetition once.
