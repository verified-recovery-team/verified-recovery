# Verified Recovery — AI Documentation

Central index for the Verified Recovery AI/RCA technical record.

## Project records

- [AI Technical Record](AI_TECHNICAL_RECORD.md)
- [AI Implementation Log](AI_IMPLEMENTATION_LOG.md)
- [Neural Model Implementation Reference](../models/NEURAL_MODEL_IMPLEMENTATION_REFERENCE.md)

## Dataset and telemetry

- [Online Boutique 2026 Dataset and Topology Provenance](../datasets/online-boutique-2026/DATASET_AND_TOPOLOGY_PROVENANCE.md)
- [Silent-Injection Investigation](../datasets/online-boutique-2026/SILENT_INJECTION_INVESTIGATION.md)
- [RCAEval Dataset Notes](../datasets/rcaeval/README.md)
- [Prometheus Resource Metrics Diagnostic](../telemetry/prometheus-resource-metrics-diagnostic-v2.txt)

## Training and experiments

- [2026 Model Evaluation](../experiments/ONLINE_BOUTIQUE_2026_MODEL_EVALUATION.md)
- [Multi-Seed Run Provenance](../experiments/MULTISEED_RUN_PROVENANCE.md)
- [Multi-Seed Results Audit](../experiments/ONLINE_BOUTIQUE_2026_MULTI_SEED_RESULTS_AUDIT.md)
- [GRU-GNN Training Protocol](../training/GRUGNN_TRAINING_PROTOCOL.md)
- [GRU-GNN Training Runner](../training/GRUGNN_TRAINING_RUNNER_README.md)
- [GRU-Only Ablation Protocol](../training/GRU_ONLY_ABLATION_PROTOCOL.md)
- [Parameter-Matched GRU-Only Protocol](../training/GRU_ONLY_PARAMETER_MATCHED_PROTOCOL.md)

## Verified status

- Dataset: 300 anomaly cases and 100 SLA-failure cases, kept separate.
- Models: MaskedGRUGNN, GRUOnly, and parameter-matched GRUOnly.
- Multi-seed evaluation: 24 completed model/campaign evaluations.
- Execution devices: 20 CUDA evaluations and 4 CPU evaluations.
- Unit tests: 38 passed.
- Standard static-GRUGNN runner passed dry-run validation. Full training was not completed.
- Missing-node inference ablation reused MaskedGRUGNN checkpoints. It was not a separately trained standard-GRUGNN baseline.

## Interpretation and limitations

- Four-seed aggregates are descriptive means and sample standard deviations, not formal significance tests.
- Anomaly and SLA-failure results must be interpreted separately.
- The 50 author-reported silent anomaly identities remain unresolved. All 300 anomaly cases were retained and marked `not_individually_assessed`.
- CUDA/Colab metadata does not contain a repository revision. Completed local CPU runs record a Git revision.
- A complete checkpoint/history inventory and complete terminal transcript have not been assembled.
- Do not claim universal graph-model superiority or a completed standard-GRUGNN baseline.

## Evidence and change-safety policy

- The local `~/verified-recovery` working tree is authoritative.
- Preserve existing datasets, checkpoints, ignored experiment directories, source files, and local AI changes.
- Do not stage all of `ai/` blindly.
- No commit, reset, or push is implied by this documentation work.

## Revision history

- Draft v1: initial technical and implementation record.
- Draft v2: source-level model reference and silent-injection investigation.
- Addendum v3: prepared dataset and graph provenance.
- Addendum v4: multi-seed run provenance.
- Addendum v5: exact per-seed metrics and correction to the all-CUDA report header.
- Final pass: consolidated index, updated provenance status, and regenerated checksums.
