# Online Boutique 2026 — model evaluation record

**Dataset output:** `ai/data/processed/online_boutique_2026/20261225T230336Z/`\
**Primary comparison output:** `ai/data/experiments/paired_model_comparison_2026/20261227T115206Z/`\
**Multi-seed output:** `ai/data/experiments/multiseed_robustness_2026/20261227T232536Z/`\
**Inference-time missing-node ablation:** `ai/data/experiments/missing_node_inference_ablation_2026/20261228T002503Z/`

## 1. Evaluation scope

The 2026 Online Boutique data contains two independent campaigns:

- anomaly: 300 cases, five root-cause classes, six fault types, ten repetitions per service/fault pair;
- SLA failure: 100 cases, five root-cause classes, twenty repetitions per service.

The models rank five root-cause services from 120-second telemetry windows. The windows include 60 seconds of post-injection data, so this is offline/window-based diagnosis.

The anomaly campaign includes all 300 released cases. The source README reports 50 silent injections but does not identify them individually; no anomaly cases were removed automatically. Results therefore describe the unfiltered anomaly campaign, not a prefiltered set of 250 individually validated observable cases.

## 2. Compared models

| Model | Graph usage | Hidden width | Graph layers | Trainable parameters |
|---|---|---:|---:|---:|
| MaskedGRUGNN | Directed graph with per-sample node/edge masking | 32 | 2 | 11,265 |
| GRUOnly | No graph message passing | 32 | 0 | 4,801 |
| GRUOnly matched | No graph message passing; larger temporal model | 53 | 0 | 11,269 |

The parameter-matched baseline is within four trainable parameters of the masked graph model (approximately 0.0355%). The parameter count is matched, not architecture: the graph-free baseline uses more parameters in temporal encoding instead of message passing.

## 3. Training/evaluation protocol

The 2026 runners use nested grouped cross-validation, grouped by repetition:

| Campaign | Outer folds | Per-fold train/test | Inner validation grouping |
|---|---:|---:|---|
| Anomaly | 10 | 270 / 30 | 9 training repetitions split into 3 groups of 3; inner train/validation 180 / 90 |
| SLA failure | 20 | 95 / 5 | 19 training repetitions split into groups of 6, 6, 7; each inner split holds one group out |

Within each outer fold, each inner split fits imputation medians, means, and scales on inner-training cases only. The runner selects the epoch with minimum case-weighted mean validation cross-entropy across the inner splits, initializes a fresh model, trains on all outer-training cases, and evaluates the held-out repetition once.

Common 2026 training defaults:

- AdamW;
- learning rate 0.001;
- weight decay 0.0001;
- batch size 8;
- maximum 80 epochs for inner selection;
- dropout 0.20;
- gradient-norm clipping 1.0;
- deterministic algorithms requested;
- four worker threads.

The primary paired comparison used seed `20261226`. The multi-seed robustness analysis used seeds `17`, `42`, `123`, and `2027`.

## 4. Paired single-seed comparison

The paired analysis validates identical held-out case IDs, true labels, and outer fold IDs across the three models. The anomaly and SLA-failure campaigns are analyzed separately.

### 4.1 Pooled out-of-fold metrics

| Campaign | Model | Cases | Top-1 | Macro-F1 | Top-3 | MRR |
|---|---|---:|---:|---:|---:|---:|
| Anomaly | MaskedGRUGNN | 300 | 0.7267 | 0.7306 | 0.8967 | 0.8219 |
| Anomaly | GRU-only | 300 | 0.7733 | 0.7750 | 0.8867 | 0.8425 |
| Anomaly | Parameter-matched GRU | 300 | 0.7567 | 0.7574 | 0.8900 | 0.8379 |
| SLA failure | MaskedGRUGNN | 100 | 0.8900 | 0.8906 | 0.9700 | 0.9370 |
| SLA failure | GRU-only | 100 | 0.7600 | 0.7533 | 1.0000 | 0.8683 |
| SLA failure | Parameter-matched GRU | 100 | 0.7100 | 0.7040 | 0.9900 | 0.8375 |

### 4.2 Paired contrasts and exploratory inference

Positive deltas favor model A. Confidence intervals use cluster bootstrap resampling of whole outer folds; fold-level sign-flip p-values are adjusted by Holm across all 12 campaign/model-pair/metric tests.

| Campaign | Contrast | Metric | Delta A−B | Fold-bootstrap 95% CI | Holm-adjusted p |
|---|---|---|---:|---:|---:|
| Anomaly | MaskedGRUGNN − GRUOnly | Top-1 | −0.0467 | [−0.0633, −0.0300] | 0.04297 |
| Anomaly | MaskedGRUGNN − GRUOnly | Macro-F1 | −0.0444 | [−0.0605, −0.0289] | 0.02344 |
| Anomaly | MaskedGRUGNN − matched GRU | Top-1 | −0.0300 | [−0.0633, +0.0033] | 0.8594 |
| Anomaly | MaskedGRUGNN − matched GRU | Macro-F1 | −0.0268 | [−0.0588, +0.0070] | 0.7266 |
| SLA failure | MaskedGRUGNN − GRUOnly | Top-1 | +0.1300 | [+0.0500, +0.2100] | 0.1025 |
| SLA failure | MaskedGRUGNN − GRUOnly | Macro-F1 | +0.1373 | [+0.0553, +0.2237] | 0.1025 |
| SLA failure | MaskedGRUGNN − matched GRU | Top-1 | +0.1800 | [+0.0700, +0.2800] | 0.07385 |
| SLA failure | MaskedGRUGNN − matched GRU | Macro-F1 | +0.1866 | [+0.0760, +0.2913] | 0.1025 |

Interpretation:

- In the anomaly campaign, the ordinary GRU-only baseline outperformed MaskedGRUGNN on top-1 and macro-F1 after Holm correction. MaskedGRUGNN and the parameter-matched GRU did not differ significantly after correction.
- In the SLA-failure campaign, MaskedGRUGNN had higher pooled top-1 and macro-F1 than both GRU-only models, but the Holm-adjusted p-values were not below 0.05.
- These results do not support a universal claim that the graph model always outperforms graph-free temporal modeling. Performance is campaign-dependent.

The bootstrap resamples whole outer folds, and the paired sign-flip tests operate on fold-level differences. The outer training sets overlap, so folds are not fully independent. The report explicitly treats the p-values and intervals as exploratory stability summaries, not definitive independent-sample inference.

## 5. Four-seed robustness

The four-seed summary reports mean ± sample standard deviation across seeds `17`, `42`, `123`, `2027`. These values are descriptive; they are not confidence intervals and are not significance tests.

| Model | Campaign | Top-1 accuracy | Macro-F1 | Top-3 accuracy | MRR |
|---|---|---:|---:|---:|---:|
| MaskedGRUGNN | Anomaly | 74.00% ± 1.78% | 74.37% ± 1.79% | 90.17% ± 0.19% | 0.8304 ± 0.0091 |
| MaskedGRUGNN | SLA failure | 90.00% ± 1.41% | 90.07% ± 1.42% | 97.50% ± 1.29% | 0.9423 ± 0.0095 |
| GRUOnly | Anomaly | 76.17% ± 0.33% | 76.28% ± 0.38% | 88.67% ± 0.90% | 0.8400 ± 0.0026 |
| GRUOnly | SLA failure | 74.50% ± 1.29% | 73.82% ± 1.58% | 96.25% ± 1.50% | 0.8566 ± 0.0073 |
| GRUOnly matched | Anomaly | 76.67% ± 1.28% | 76.89% ± 1.27% | 89.00% ± 1.56% | 0.8426 ± 0.0083 |
| GRUOnly matched | SLA failure | 76.50% ± 1.29% | 75.73% ± 1.58% | 95.75% ± 0.96% | 0.8618 ± 0.0068 |

### 5.1 Execution-environment correction

The generated report header says `Training device: CUDA`. The included `per_seed_metrics.csv` contradicts this as a blanket statement. It records:

- 20 of 24 runs on CUDA (`2.14.1+cu130`);
- 4 of 24 runs on CPU (`2.16.0+cpu`).

The four CPU runs were seed 17 for MaskedGRUGNN and ordinary GRUOnly, in both campaigns. All matched-GRU runs, including seed 17, and all seed 42/123/2027 runs used CUDA. The per-run CSV metadata is the authoritative evidence; the report header should be corrected in any later consolidated report.

This environment variation is a reproducibility limitation. The mean/SD summaries should be accompanied by this note rather than implying all 24 runs used one identical hardware/software stack.

## 6. Missing-node masking: inference-time ablation

Output: `ai/data/experiments/missing_node_inference_ablation_2026/20261228T002503Z/`.

The experiment reuses the same trained MaskedGRUGNN checkpoint weights and evaluates two modes on identical held-out cases:

- `masked_dynamic`: MaskedGRUGNN with per-sample node/edge masking;
- `static_graph_no_mask`: the identical checkpoint weights loaded into standard GRUGNN using the full static graph without dynamic masking.

No training or parameter update occurs during this ablation. It isolates the direct inference-time effect of applying the mask to those trained weights. It is **not** a separately trained standard-GRUGNN comparison and does not measure any effect of masking on optimization or learned weights.

The output contains 1,600 paired case predictions: 1,200 anomaly predictions (300 cases × 4 seeds) and 400 SLA-failure predictions (100 cases × 4 seeds). The audit recorded zero top-1 prediction changes. Top-1, macro-F1, and top-3 summaries are identical. The only nonzero aggregate metric difference is a very small anomaly MRR change: static mode mean 0.8304028 versus masked mean 0.8303611 (difference approximately +0.0000417). SLA-failure metrics match exactly in the recorded summary. The report's `warnings.json` is empty.

Evaluation ran on CPU for all 16 model-mode/campaign/seed evaluations. Checkpoint training devices, recorded separately in `per_seed_metrics.csv`, were 12 CUDA and 4 CPU.

The graph inventory recorded for this topology has no outgoing edges from `redis-cart` and one incoming edge from `cartservice`. Because the 2026 dataset has no Redis telemetry, this is a plausible topology-specific reason for the negligible difference, but the ablation itself does not isolate or prove that explanation. The observed no-change result applies to these checkpoints, this data, and inference-time toggling. It is not proof that missing-node masking is irrelevant in other topologies, data conditions, or separately trained models.

## 7. Standard GRUGNN training baseline status

A separate runner, `ai/scripts/training/train_gru_gnn_standard_2026.py`, was created to train standard GRUGNN without dynamic availability masking under the same 2026 grouped-CV pipeline. Dry-run validation passed both campaigns and all 30 outer folds against real prepared data. The standard and masked model state-dict structure and default trainable parameter count (11,265) were checked as compatible.

A full training run was not completed. Colab's free compute allocation had been exhausted and the restarted runtime was CPU-only. Do not present a trained static-GRUGNN result. The completed missing-node experiment is inference-only, as stated above.

## 8. Overall interpretation

- Graph message passing did not improve anomaly-campaign top-1/macro-F1 over the ordinary GRU-only model in the paired seed-20261226 comparison; the difference remained after Holm correction.
- The graph model performed better on the SLA-failure campaign, but the fold-level evidence did not remain significant after Holm correction.
- Four-seed means show the same broad campaign-dependent pattern; they are descriptive and are affected by mixed execution environments.
- Toggling dynamic node/edge masking at inference did not change top-1 predictions in the 1,600 paired predictions, but that experiment reused identical trained weights and cannot answer whether separately training the standard graph model would behave differently.
- The anomaly campaign results include all 300 cases, including the source-reported 50 silent anomalies whose identities remain unknown.

## 9. Artifact inventory

Paired comparison:

- `REPORT.md`
- `paired_comparison_summary.json`
- fold-pair and comparison CSVs (where retained in the full local output)

Multi-seed:

- `REPORT.md`
- `per_seed_metrics.csv`
- `summary_mean_std.csv`
- `paired_seed_differences.csv`
- `summary.json`

Inference-time ablation:

- `REPORT.md`
- `per_seed_metrics.csv`
- `summary_mean_std.csv`
- `paired_seed_differences.csv`
- `paired_case_predictions.csv`
- `warnings.json`
