# Online Boutique 2026 — Four-Seed Model Experiment Provenance

**Documentation revision:** Addendum v4\
**Aggregate output:** `ai/data/experiments/multiseed_robustness_2026/20261227T232536Z/`\
**Seeds:** `17`, `42`, `123`, `2027`\
**Campaigns:** anomaly injections and SLA failures, evaluated separately\
**Evaluation count:** 24 completed model/campaign evaluations (20 CUDA, 4 CPU)

This document maps the recorded run metadata to the four-seed aggregate experiment. It is an additive record. It does not copy, move, or modify checkpoints, datasets, source code, or experiment outputs.

## 1. Experiment design and comparison contract

The four-seed robustness experiment compares three model variants on the same prepared Online Boutique 2026 data:

| Variant | Model class | Parameters | Main distinction |
|---|---|---:|---|
| Masked graph model | `MaskedGRUGNN` | 11,265 | Temporal GRU/attention followed by directed graph message passing; dynamically masks unavailable nodes and incident edges per case |
| Temporal baseline | `GRUOnly` | 4,801 | Shared temporal GRU/attention with no graph message passing or cross-node communication |
| Parameter-matched temporal baseline | `GRUOnly` (`gru_only_matched`) | 11,269 | Graph-free temporal model with a wider hidden state (53) to approximately match the graph model's parameter count |

The parameter-matched baseline differs from MaskedGRUGNN by four parameters (approximately 0.0355%). It tests whether a graph-model result can be attributed simply to model capacity. `GRUOnly` at hidden width 32 is the standard smaller temporal baseline.

**Important scope distinction:** these three four-seed variants do not include a separately trained, conventional unmasked `GRUGNN` baseline. The separate missing-node inference ablation reused MaskedGRUGNN checkpoints and compared dynamic masking with static full-graph inference; it was not a separately trained unmasked-GNN experiment.

### 1.1 Shared training/evaluation protocol

The run configurations record the following protocol:

- The anomaly and failure campaigns are kept separate; they are not merged into one classification task.
- Outer evaluation holds out a repetition/group (leave-one-repetition-out). The anomaly campaign uses 10 outer groups; the failure campaign uses 20.
- Each outer training set is divided into three disjoint inner validation groups.
- Median imputation and z-score normalization are fitted on the relevant inner-training subset only. After epoch selection, preprocessing is refitted on the complete outer-training partition.
- Epoch selection uses the case-weighted mean inner validation loss. The selected model is refitted from scratch on the outer-training cases and evaluated once on the untouched outer test group.
- The loss is `CrossEntropyLoss` on raw logits; no softmax is applied before the loss.
- The sample window is injection start −60 seconds through injection start +59 seconds (120 one-second samples). This is offline window-based diagnosis using post-injection evidence, not pre-fault prediction.
- The model input is five telemetry channels plus five observation-mask channels, for 10 input channels per node.
- All 300 anomaly cases were retained, including the 50 author-reported silent cases whose individual IDs were not published. An explicit CLI acknowledgement was used for anomaly runs. Do not describe these 300 as individually screened or the remaining 250 as a confirmed clean subset.

The comparator run configurations explicitly state that, for a given seed, the comparison uses the same outer and inner splits, fold-local preprocessing, inner/final seed schedule, optimizer, and training hyperparameters across the masked model and temporal baseline. The matched temporal configuration records the same comparison contract.

### 1.2 Recorded hyperparameters

The GRUOnly and parameter-matched GRUOnly configs explicitly record:

| Setting | Value |
|---|---:|
| Batch size | 8 |
| Maximum epochs | 80 |
| Dropout | 0.2 |
| Learning rate | 0.001 |
| Optimizer | AdamW |
| Weight decay | 0.0001 |
| Gradient clipping norm | 1.0 |
| CPU threads | 4 |
| Deterministic mode | enabled |
| Loss | CrossEntropyLoss on raw logits |

`GRUOnly` uses hidden width 32 and classifier width 16 by default (4,801 parameters). The parameter-matched variant uses hidden width 53 and classifier width 16 (11,269 parameters). The MaskedGRUGNN configs identify hidden width 32, two graph layers, dropout 0.2, five telemetry channels, 10 channels after mask concatenation, and 11,265 parameters in run metadata. The run metadata and configuration files remain the authoritative source for any per-run differences.

## 2. Completed run mapping

A run directory ending in one timestamp may contain one campaign or both campaigns. The `campaigns` field in `run_metadata.json` is authoritative for that directory; do not assume every timestamp directory corresponds to exactly one evaluation.

### 2.1 MaskedGRUGNN

| Seed | Campaign | Run directory | Device | Status |
|---:|---|---|---|---|
| 17 | anomaly + failure | `ai/data/experiments/gru_gnn_masked_2026_multiseed/seed_17/20261227T115630Z/` | CPU | COMPLETED |
| 42 | anomaly | `ai/data/experiments/gru_gnn_masked_2026_multiseed/seed_42/20261227T181110Z/` | CUDA | COMPLETED |
| 42 | failure | `ai/data/experiments/gru_gnn_masked_2026_multiseed/seed_42/20261227T182151Z/` | CUDA | COMPLETED |
| 123 | anomaly | `ai/data/experiments/gru_gnn_masked_2026_multiseed/seed_123/20261227T185237Z/` | CUDA | COMPLETED |
| 123 | failure | `ai/data/experiments/gru_gnn_masked_2026_multiseed/seed_123/20261227T190254Z/` | CUDA | COMPLETED |
| 2027 | anomaly | `ai/data/experiments/gru_gnn_masked_2026_multiseed/seed_2027/20261227T193338Z/` | CUDA | COMPLETED |
| 2027 | failure | `ai/data/experiments/gru_gnn_masked_2026_multiseed/seed_2027/20261227T194427Z/` | CUDA | COMPLETED |

Seed 17 was executed as a single CPU run covering both campaigns. Seeds 42, 123, and 2027 have separate anomaly and failure CUDA run directories.

### 2.2 GRUOnly

| Seed | Campaign | Run directory | Device | Status |
|---:|---|---|---|---|
| 17 | anomaly + failure | `ai/data/experiments/gru_only_2026_multiseed/seed_17/20261227T144623Z/` | CPU | COMPLETED |
| 42 | anomaly | `ai/data/experiments/gru_only_2026_multiseed/seed_42/20261227T183014Z/` | CUDA | COMPLETED |
| 42 | failure | `ai/data/experiments/gru_only_2026_multiseed/seed_42/20261227T183645Z/` | CUDA | COMPLETED |
| 123 | anomaly | `ai/data/experiments/gru_only_2026_multiseed/seed_123/20261227T191119Z/` | CUDA | COMPLETED |
| 123 | failure | `ai/data/experiments/gru_only_2026_multiseed/seed_123/20261227T191738Z/` | CUDA | COMPLETED |
| 2027 | anomaly | `ai/data/experiments/gru_only_2026_multiseed/seed_2027/20261227T195313Z/` | CUDA | COMPLETED |
| 2027 | failure | `ai/data/experiments/gru_only_2026_multiseed/seed_2027/20261227T195947Z/` | CUDA | COMPLETED |

Seed 17 was executed as a single CPU run covering both campaigns. Seeds 42, 123, and 2027 have separate anomaly and failure CUDA run directories.

### 2.3 Parameter-matched GRUOnly

| Seed | Campaign | Run directory | Device | Status |
|---:|---|---|---|---|
| 17 | anomaly | `ai/data/experiments/gru_only_matched_2026_multiseed/seed_17/20261227T175943Z/` | CUDA | COMPLETED |
| 17 | failure | `ai/data/experiments/gru_only_matched_2026_multiseed/seed_17/20261227T180620Z/` | CUDA | COMPLETED |
| 42 | anomaly | `ai/data/experiments/gru_only_matched_2026_multiseed/seed_42/20261227T184145Z/` | CUDA | COMPLETED |
| 42 | failure | `ai/data/experiments/gru_only_matched_2026_multiseed/seed_42/20261227T184752Z/` | CUDA | COMPLETED |
| 123 | anomaly | `ai/data/experiments/gru_only_matched_2026_multiseed/seed_123/20261227T192229Z/` | CUDA | COMPLETED |
| 123 | failure | `ai/data/experiments/gru_only_matched_2026_multiseed/seed_123/20261227T192844Z/` | CUDA | COMPLETED |
| 2027 | anomaly | `ai/data/experiments/gru_only_matched_2026_multiseed/seed_2027/20261227T200447Z/` | CUDA | COMPLETED |
| 2027 | failure | `ai/data/experiments/gru_only_matched_2026_multiseed/seed_2027/20261227T201107Z/` | CUDA | COMPLETED |

The matched seed-17 results in the aggregate come from the two completed CUDA campaign runs above, not from the earlier incomplete CPU attempt described below.

## 3. Incomplete attempt and exclusion from the aggregate

The following directory is present:

`ai/data/experiments/gru_only_matched_2026_multiseed/seed_17/20261227T174202Z/`

Its `run_metadata.json` records:

- device: CPU;
- campaign: anomaly and failure;
- seed: 17;
- model parameter count: 11,269;
- `run_status: RUNNING`;
- start time: `2026-12-27T17:42:02.192961+00:00`;
- no recorded finish time.

It must not be described as a completed training run or included as a completed evaluation. The later completed seed-17 matched-GRU anomaly and failure runs are the CUDA directories `20261227T175943Z` and `20261227T180620Z`. This mapping reconciles the completed aggregate count of 20 CUDA and 4 CPU campaign evaluations.

## 4. Aggregate run-count reconciliation

| Model variant | CUDA campaign evaluations | CPU campaign evaluations | Total |
|---|---:|---:|---:|
| MaskedGRUGNN | 6 | 2 | 8 |
| GRUOnly | 6 | 2 | 8 |
| Parameter-matched GRUOnly | 8 | 0 | 8 |
| **Total** | **20** | **4** | **24** |

The two CPU run directories for seed 17 in MaskedGRUGNN and GRUOnly each cover both campaigns, so each directory contributes two CPU campaign evaluations. The four CPU evaluations are therefore the anomaly and failure results for those two model variants at seed 17. All completed parameter-matched runs, including seed 17, used CUDA.

The aggregate artifacts are:

- `REPORT.md`
- `summary.json`
- `summary_mean_std.csv`
- `per_seed_metrics.csv`
- `paired_seed_differences.csv`

All are located in `ai/data/experiments/multiseed_robustness_2026/20261227T232536Z/`. The per-seed CSV is the appropriate detailed source for seed-level numerical results; the summary JSON and report provide aggregate statistics. Do not reconstruct seed-level metrics from rounded mean±standard-deviation values.

## 5. Runtime and code provenance

### 5.1 CUDA / Colab runs

The completed CUDA run metadata records:

- Python `3.13.18`;
- NumPy `2.4.6`;
- PyTorch `2.14.1+cu130`;
- Linux `6.6.159+` with x86_64 and glibc 2.39;
- four CPU threads;
- `device: cuda`;
- prepared data under `/content/verified-recovery/ai/data/processed/online_boutique_2026/20261225T230336Z`.

The GPU run metadata reports `repository_revision: null`. Consequently, the metadata does not cryptographically bind those CUDA results to a particular Git commit. Do not assign the local CPU commit ID to the Colab runs. The project experiment record identifies the free Colab GPU environment; no paid GPU usage is recorded.

### 5.2 Local CPU runs

The two completed CPU runs (MaskedGRUGNN seed 17 and GRUOnly seed 17) record:

- Python `3.13.17` (Anaconda build);
- NumPy `2.5.5`;
- PyTorch `2.16.0+cpu`;
- Linux `7.3.7-arch1-1-x86_64` with glibc 2.44;
- four CPU threads;
- repository revision `5bb56282e88ea4b2ac064c705efb269679ccfc5d`;
- prepared data at `/home/khaled/verified-recovery/ai/data/processed/online_boutique_2026/20261225T230336Z`.

The revision is recorded in the CPU run metadata. It should not be assumed to identify the source revision used by the later CUDA runs.

## 6. Aggregate metrics — interpretation boundary

The four-seed robustness report is descriptive across four seeds. The previously recorded mean ± standard-deviation metrics are:

| Model | Anomaly Top-1 accuracy | Anomaly macro-F1 | Failure Top-1 accuracy | Failure macro-F1 |
|---|---:|---:|---:|---:|
| MaskedGRUGNN | 74.0 ± 1.8% | 74.4 ± 1.8% | 90.0 ± 1.4% | 90.1 ± 1.4% |
| GRUOnly | 76.2 ± 0.3% | 76.3 ± 0.4% | 74.5 ± 1.3% | 73.8 ± 1.6% |
| Parameter-matched GRUOnly | 76.7 ± 1.3% | 76.9 ± 1.3% | 76.5 ± 1.3% | 75.7 ± 1.6% |

These are mean ± standard deviation over the four seed-level results for each model/campaign. They are not confidence intervals and do not by themselves establish statistical significance. The campaigns are separate tasks and should not be pooled into one headline metric. Refer to the paired-comparison experiment report for the separate inferential analysis; do not infer a causal benefit of graph message passing from these descriptive averages alone.

The mixed CPU/GPU execution is a reproducibility caveat. The four CPU campaign evaluations were run with a different PyTorch and NumPy stack from the 20 CUDA campaign evaluations. The aggregate report records device counts; comparisons should be interpreted with this execution heterogeneity disclosed.

## 7. Related experiments that are not part of the 24-evaluation matrix

### 7.1 Paired model comparison

`ai/data/experiments/paired_model_comparison_2026/20261227T115206Z/`

Contains the paired fold-level comparison and statistical summaries. It is a separate analysis from the four-seed robustness matrix.

### 7.2 Missing-node inference ablation

`ai/data/experiments/missing_node_inference_ablation_2026/20261228T002503Z/`

This ablation reuses trained MaskedGRUGNN checkpoints and changes inference-time masking behavior. It reports paired predictions and metrics but performs no new training. It must not be cited as a separately trained standard GRUGNN baseline.

### 7.3 Standard-GRUGNN runner

`ai/scripts/training/train_gru_gnn_standard_2026.py` had a dry-run/preflight validation. A completed full standard-GRUGNN training baseline is not part of the documented four-seed experiment.

## 8. Reproduction and audit checklist

Before treating this record as a fully reproducible experiment package, preserve or capture the following from the local project:

1. The complete `run_config.json` and `run_metadata.json` for every listed run directory.
2. The checkpoint and per-fold metric files referenced by each completed run.
3. The exact `per_seed_metrics.csv`, `summary.json`, and `REPORT.md` from the aggregate directory.
4. A source-code commit or source-tree checksum for the Colab runs, because their metadata has `repository_revision: null`.
5. The software environment lock/export for the Colab GPU environment and local CPU environment.
6. Any run logs that explain the incomplete matched-GRU seed-17 CPU attempt and its later CUDA reruns.

No commands in this addendum should be interpreted as authorization to rerun training, overwrite experiment outputs, alter the current Git working tree, or reconcile local AI files with a remote repository.
