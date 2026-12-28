# Online Boutique 2026 — Multi-Seed Results Audit

**Audit source:** local experiment outputs under `ai/data/experiments/multiseed_robustness_2026/20261227T232536Z/`\
**Seeds:** 17, 42, 123, 2027\
**Campaigns:** anomaly (300 cases) and SLA failure (100 cases), kept separate\
**Models:** `MaskedGRUGNN`, `GRUOnly`, `GRUOnly matched`

## 1. Result files inspected

The reported aggregate is represented by:

- `REPORT.md`
- `summary.json`
- `per_seed_metrics.csv`
- `summary_mean_std.csv`
- `paired_seed_differences.csv`

The per-seed CSV identifies each of the 24 model/campaign evaluations by model, seed, campaign, run directory, device, PyTorch version, and metrics. It contains 24 rows: three models × four seeds × two campaigns.

## 2. Corrected device provenance

The aggregate report's header currently says **`Training device: CUDA`**. That statement is incorrect and must be corrected.

The per-seed records show:

| Device | Evaluation count | Runs |
|---|---:|---|
| CUDA | 20 | All 8 matched-GRU evaluations; 6 MaskedGRUGNN evaluations; 6 ordinary GRUOnly evaluations |
| CPU | 4 | Seed 17, both campaigns, MaskedGRUGNN and ordinary GRUOnly |
| **Total** | **24** | **24/24 validated evaluations** |

The four CPU evaluations used PyTorch `2.16.0+cpu` on Linux x86_64. The twenty CUDA evaluations used PyTorch `2.14.1+cu130` on a Linux x86_64 runtime. Therefore, the seed aggregate mixes execution devices and PyTorch builds. Device/runtime is a reproducibility caveat; the aggregate should not be described as an all-CUDA experiment.

Replace the report's training-device line with:

> **Training devices:** 20 CUDA evaluations and 4 CPU evaluations. Seed 17's MaskedGRUGNN and ordinary GRUOnly evaluations for both campaigns ran on CPU; all other evaluations ran on CUDA. See `per_seed_metrics.csv` for run-level provenance.

The completed matched-GRU seed-17 anomaly and failure evaluations are CUDA runs at:

- `ai/data/experiments/gru_only_matched_2026_multiseed/seed_17/20261227T175943Z`
- `ai/data/experiments/gru_only_matched_2026_multiseed/seed_17/20261227T180620Z`

An earlier seed-17 matched-GRU attempt is marked `RUNNING` in its run metadata and is not one of the 24 completed evaluations.

## 3. Aggregate metrics

Values are mean ± **sample** standard deviation across the four seeds. Standard deviations describe between-seed variation; they are not confidence intervals. The four-seed paired differences are descriptive and are not formal significance tests.

| Model | Campaign | Top-1 accuracy | Macro-F1 | Top-3 accuracy | MRR |
|---|---|---:|---:|---:|---:|
| MaskedGRUGNN | Anomaly | 74.00% ± 1.78% | 74.37% ± 1.79% | 90.17% ± 0.19% | 0.8304 ± 0.0091 |
| MaskedGRUGNN | SLA failure | 90.00% ± 1.41% | 90.07% ± 1.42% | 97.50% ± 1.29% | 0.9423 ± 0.0095 |
| GRUOnly | Anomaly | 76.17% ± 0.33% | 76.28% ± 0.38% | 88.67% ± 0.90% | 0.8400 ± 0.0026 |
| GRUOnly | SLA failure | 74.50% ± 1.29% | 73.82% ± 1.58% | 96.25% ± 1.50% | 0.8566 ± 0.0073 |
| GRUOnly matched | Anomaly | 76.67% ± 1.28% | 76.89% ± 1.27% | 89.00% ± 1.56% | 0.8426 ± 0.0083 |
| GRUOnly matched | SLA failure | 76.50% ± 1.29% | 75.73% ± 1.58% | 95.75% ± 0.96% | 0.8618 ± 0.0068 |

### Interpretation bounded by the results

- **Anomaly campaign:** `GRUOnly matched` has the highest mean Top-1 accuracy and Macro-F1. `MaskedGRUGNN` has the highest mean Top-3 accuracy, while its mean Top-1 and Macro-F1 are lower than both GRU-only variants.
- **SLA-failure campaign:** `MaskedGRUGNN` has the highest mean Top-1 accuracy, Macro-F1, Top-3 accuracy, and MRR among these three evaluated variants.
- These results do not support a universal claim that graph message passing is superior. Performance differs by campaign and metric.
- The matched GRU baseline has 11,269 parameters versus 11,265 for `MaskedGRUGNN` (four more parameters). Ordinary `GRUOnly` has 4,801 parameters.
- The comparison uses only four random seeds. Treat the results as descriptive robustness evidence, not a statistical significance test.

## 4. Per-seed values

Values below are copied from `per_seed_metrics.csv`. The run directory is shown once per model/seed/campaign row so each aggregate contribution remains traceable.

| Model | Seed | Campaign | Device | PyTorch | Top-1 | Macro-F1 | Top-3 | MRR | Run directory |
|---|---:|---|---|---|---:|---:|---:|---:|---|
| MaskedGRUGNN | 17 | anomaly | CPU | 2.16.0+cpu | 0.750000 | 0.753680 | 0.903333 | 0.836278 | `gru_gnn_masked_2026_multiseed/seed_17/20261227T115630Z` |
| MaskedGRUGNN | 17 | failure | CPU | 2.16.0+cpu | 0.900000 | 0.901729 | 0.980000 | 0.943333 | `gru_gnn_masked_2026_multiseed/seed_17/20261227T115630Z` |
| MaskedGRUGNN | 42 | anomaly | CUDA | 2.14.1+cu130 | 0.746667 | 0.748115 | 0.900000 | 0.832611 | `gru_gnn_masked_2026_multiseed/seed_42/20261227T181110Z` |
| MaskedGRUGNN | 42 | failure | CUDA | 2.14.1+cu130 | 0.890000 | 0.890151 | 0.970000 | 0.935333 | `gru_gnn_masked_2026_multiseed/seed_42/20261227T182151Z` |
| MaskedGRUGNN | 123 | anomaly | CUDA | 2.14.1+cu130 | 0.713333 | 0.717321 | 0.903333 | 0.816889 | `gru_gnn_masked_2026_multiseed/seed_123/20261227T185237Z` |
| MaskedGRUGNN | 123 | failure | CUDA | 2.14.1+cu130 | 0.920000 | 0.920459 | 0.990000 | 0.955333 | `gru_gnn_masked_2026_multiseed/seed_123/20261227T190254Z` |
| MaskedGRUGNN | 2027 | anomaly | CUDA | 2.14.1+cu130 | 0.750000 | 0.755796 | 0.900000 | 0.835667 | `gru_gnn_masked_2026_multiseed/seed_2027/20261227T193338Z` |
| MaskedGRUGNN | 2027 | failure | CUDA | 2.14.1+cu130 | 0.890000 | 0.890553 | 0.960000 | 0.935000 | `gru_gnn_masked_2026_multiseed/seed_2027/20261227T194427Z` |
| GRUOnly | 17 | anomaly | CPU | 2.16.0+cpu | 0.763333 | 0.764733 | 0.900000 | 0.843444 | `gru_only_2026_multiseed/seed_17/20261227T144623Z` |
| GRUOnly | 17 | failure | CPU | 2.16.0+cpu | 0.760000 | 0.753825 | 0.950000 | 0.865333 | `gru_only_2026_multiseed/seed_17/20261227T144623Z` |
| GRUOnly | 42 | anomaly | CUDA | 2.14.1+cu130 | 0.763333 | 0.765060 | 0.880000 | 0.838444 | `gru_only_2026_multiseed/seed_42/20261227T183014Z` |
| GRUOnly | 42 | failure | CUDA | 2.14.1+cu130 | 0.750000 | 0.745956 | 0.950000 | 0.857000 | `gru_only_2026_multiseed/seed_42/20261227T183645Z` |
| GRUOnly | 123 | anomaly | CUDA | 2.14.1+cu130 | 0.756667 | 0.757131 | 0.883333 | 0.837722 | `gru_only_2026_multiseed/seed_123/20261227T191119Z` |
| GRUOnly | 123 | failure | CUDA | 2.14.1+cu130 | 0.730000 | 0.717383 | 0.970000 | 0.847500 | `gru_only_2026_multiseed/seed_123/20261227T191738Z` |
| GRUOnly | 2027 | anomaly | CUDA | 2.14.1+cu130 | 0.763333 | 0.764100 | 0.883333 | 0.840222 | `gru_only_2026_multiseed/seed_2027/20261227T195313Z` |
| GRUOnly | 2027 | failure | CUDA | 2.14.1+cu130 | 0.740000 | 0.735550 | 0.980000 | 0.856667 | `gru_only_2026_multiseed/seed_2027/20261227T195947Z` |
| GRUOnly matched | 17 | anomaly | CUDA | 2.14.1+cu130 | 0.763333 | 0.766356 | 0.886667 | 0.839111 | `gru_only_matched_2026_multiseed/seed_17/20261227T175943Z` |
| GRUOnly matched | 17 | failure | CUDA | 2.14.1+cu130 | 0.760000 | 0.748730 | 0.970000 | 0.858667 | `gru_only_matched_2026_multiseed/seed_17/20261227T180620Z` |
| GRUOnly matched | 42 | anomaly | CUDA | 2.14.1+cu130 | 0.776667 | 0.779011 | 0.906667 | 0.851167 | `gru_only_matched_2026_multiseed/seed_42/20261227T184145Z` |
| GRUOnly matched | 42 | failure | CUDA | 2.14.1+cu130 | 0.780000 | 0.771070 | 0.950000 | 0.867000 | `gru_only_matched_2026_multiseed/seed_42/20261227T184752Z` |
| GRUOnly matched | 123 | anomaly | CUDA | 2.14.1+cu130 | 0.776667 | 0.778414 | 0.896667 | 0.847222 | `gru_only_matched_2026_multiseed/seed_123/20261227T192229Z` |
| GRUOnly matched | 123 | failure | CUDA | 2.14.1+cu130 | 0.750000 | 0.739253 | 0.950000 | 0.853667 | `gru_only_matched_2026_multiseed/seed_123/20261227T192844Z` |
| GRUOnly matched | 2027 | anomaly | CUDA | 2.14.1+cu130 | 0.750000 | 0.751946 | 0.870000 | 0.832722 | `gru_only_matched_2026_multiseed/seed_2027/20261227T200447Z` |
| GRUOnly matched | 2027 | failure | CUDA | 2.14.1+cu130 | 0.770000 | 0.770000 | 0.960000 | 0.867833 | `gru_only_matched_2026_multiseed/seed_2027/20261227T201107Z` |

## 5. Reproducibility notes and limitations

1. The four-seed aggregate contains mixed CPU/GPU execution and mixed PyTorch versions. This should be reported prominently.
2. Run metadata for Colab/CUDA executions has `repository_revision: null`; the GPU executions are not pinned by recorded Git commit in the supplied metadata. The local CPU executions record revision `5bb56282e88ea4b2ac064c705efb269679ccfc5d`.
3. The reported values are based on four seeds and are descriptive. Do not label seed standard deviations as confidence intervals.
4. Keep anomaly and SLA-failure campaigns separate. Their case counts and task distributions differ.
5. All 300 anomaly cases were retained, including the 50 author-reported silent cases whose individual IDs were not supplied by the dataset README. They were not individually verified or automatically excluded.
6. This experiment evaluates offline window-based diagnosis on the 120-second window from injection start minus 60 seconds through injection start plus 59 seconds. It is not a pre-injection prediction task.

## 6. Source-of-truth hierarchy

For the exact row-level execution provenance and reported per-seed performance, use `per_seed_metrics.csv`. For aggregate means, sample standard deviations, minima, and maxima, use `summary.json` and `summary_mean_std.csv`. The narrative header in `REPORT.md` must be corrected to reflect the mixed execution devices.
