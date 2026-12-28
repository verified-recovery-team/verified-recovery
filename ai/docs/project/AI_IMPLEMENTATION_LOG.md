# Verified Recovery AI — implementation and experiment log

This document records the implementation work and the reason each source component exists. Add future milestones chronologically; do not replace older entries when a later implementation supersedes an earlier one.

## 1. Repository and change-safety context

- Authoritative project working tree: `~/verified-recovery` (`/home/khaled/verified-recovery`).
- Working branch at the status snapshot: `feature/vr-pie-dataset-pipeline`.
- The user's standing instruction is that the local working tree is authoritative. The remote GitHub repository is inconsistent in AI-related files; do not pull, reset, or overwrite local AI files from remote state automatically.
- Preserve existing local changes and inspect exact paths before staging or modifying anything.
- `ai/data/` is ignored and contains datasets, run outputs, checkpoints, and audit artefacts. Do not regenerate into an existing output directory or remove it as cleanup.
- No commit, push, staging, or tracked-file edit was performed as part of the work represented by this log.

## 2. Earlier data and telemetry engineering

### 2.1 RCAEval acquisition and validation

The RCAEval repository used for the earlier benchmark was `phamquiluan/RCAEval`, pinned in the acquisition audit to revision `8b6c06a7a15bcecdbf70b611a13b789c5925dc17`. The broader index contained 735 cases, with 90 RE2-OB Online Boutique cases used for the five-class, six-fault model protocol. The recorded telemetry audit covered 128,742 metric rows, 15,053,223 log rows, 34,461,235 trace rows, and 86 metric columns for the selected audited data. The audit scripts are:

- `ai/scripts/datasets/audit_rcaeval_acquisition.py`
- `ai/scripts/datasets/audit_rcaeval_metrics.py`
- `ai/scripts/datasets/prepare_rcaeval_training_data.py`

The dataset documentation is `ai/docs/datasets/rcaeval/README.md`. It documents the benchmark suites, source formats, case index, and the lossless Parquet conversion characteristics. The 90-case RE2-OB prepared data is separate from the 400-case Online Boutique 2026 campaign.

### 2.2 ARISE cross-service compatibility audit

The Online Boutique simple ARISE archive was verified using SHA-256 `40b75376e0f147aca5bafb754defb89af0d4d11ccb44f5daf7454685ea563cf7` (the recorded file was approximately 29 MB). The audit counted 6,720 records, 2,332 run/episode/window groups, and 2,194 multi-service groups. Cross-service window boundaries were identical in the checked groups. Window durations were 30.000524–624.20452 seconds. Counts by services per group were 2 services: 387 groups; 3 services: 1,420; 4 services: 387. Other ARISE archives were inventoried for Online Boutique and OpenTelemetry demo datasets. These compatibility checks were not merged into the supervised Online Boutique 2026 training matrix.

### 2.3 Online Boutique graph and runtime

The graph artifact set was generated for Online Boutique v0.10.7 and checked as 11 nodes / 15 directed edges. The CSV validation recorded 16 lines including header, 11 columns, LF-only line endings, and exit code 0. DOT, JSON, and Markdown graph representations were also present in the local project history.

The runtime was Minikube with Online Boutique services in the `default` namespace and an OpenTelemetry Collector in `monitoring`. The Collector was `otel/opentelemetry-collector-contrib:0.166.0`. Its baseline config used OTLP gRPC `4317`, batch processing, Prometheus exporter `8889`, and the `span_metrics` connector with a 15-second flush interval. The live traces pipeline exported only span metrics; the attempted `service_graph` connector update was not confirmed as applied. A debug trace file showed `productcatalogservice` gRPC client/server spans for `GetProduct` and `ListProducts`.

### 2.4 Prometheus resource metrics

A 30-minute Prometheus extraction covered `2026-12-22T04:05:00Z` to `2026-12-22T04:35:00Z` on a 30-second grid. Readiness, endpoints, restarts, and latency query outputs were validated. CPU/memory/throttling collection was initially insufficient, then kubelet/cAdvisor resource series were obtained after Prometheus was started. Details are in `ai/docs/telemetry/prometheus-resource-metrics-diagnostic-v2.txt`.

## 3. 2026 dataset preparation implementation

### Source file

`ai/scripts/datasets/prepare_online_boutique_2026_data.py` (841 lines in the source bundle).

### Responsibilities

- Reads the anomaly and SLA-failure ZIP archives directly without modifying them.
- Parses and validates injection metadata and filename IDs.
- Indexes time-bounded metric JSON files.
- Builds raw 120-second `[cases, 120, 11, 5]` tensors at one-second sampling.
- Preserves raw values, source metadata, and a finite-value observation mask.
- Builds the graph adjacency/edge-index and structurally supported feature mask.
- Rejects duplicates within/between campaigns and exact window duplicates against prepared RE2-OB.
- Writes SHA-256 hashes and a preparation summary.
- Refuses to overwrite an existing destination directory.

### Prepared output contract

`ai/data/processed/online_boutique_2026/20261225T230336Z/`

Core expected files:

- `X_raw_anomaly.npy`, `X_raw_failure.npy`
- `observation_mask_anomaly.npy`, `observation_mask_failure.npy`
- `labels_anomaly.npy`, `labels_failure.npy`
- `fault_type_labels_anomaly.npy`, `fault_type_labels_failure.npy`
- `anomaly_case_manifest.csv`, `failure_case_manifest.csv`, `case_manifest.csv`
- `feature_mask.npy`, `adjacency.npy`, `edge_index.npy`, `graph.json`
- `preparation_summary.json`

The uploaded bundle contains the anomaly manifest but not the preparation summary, all arrays, graph artifacts, or the failure manifest. The complete local prepared dataset remains authoritative.

## 4. Neural model implementations

### 4.1 Static directed graph model: `GRUGNN`

**Source:** `ai/models/gru_gnn.py`.

The base `GRUGNN` is a custom temporal-plus-directed-message-passing model. It is deliberately limited to neural computation: it does not load datasets, fit preprocessing statistics, train itself, or save checkpoints.

Implementation details confirmed from the exact terminal source:

- Constructor accepts a square directed adjacency matrix. `A[u,v] > 0` means `u` calls/depends on `v`.
- Validates adjacency dimensions, finiteness and nonnegative weights; node names and class names must be unique and map correctly to the adjacency order.
- Precomputes row-normalized incoming aggregation from `A.T` and outgoing aggregation from `A`; zero-degree rows stay zero.
- Registers adjacency, incoming/outgoing aggregations and canonical root-cause node indices as buffers. These are not trainable weights, move with `.to(device)`, and persist in `state_dict`.
- Uses a shared one-layer unidirectional GRU (`batch_first=True`) for every node. Input telemetry values are concatenated with the Boolean observation mask cast to the model parameter dtype.
- Uses a bias-free `Linear(hidden,1)` attention scorer, softmax over time, and weighted temporal pooling.
- Each directed graph layer uses separate self, incoming and outgoing linear projections, summed before LayerNorm and GELU, followed by dropout and a residual connection.
- Default graph depth is two layers. The shared node classifier is `Linear(32,16) -> GELU -> Dropout -> Linear(16,1)` at the default hidden width.
- Scores all graph nodes and selects five logits in the fixed root-cause order: checkout, currency, email, product catalog, recommendation.
- Returns raw logits; the loss/training runner applies cross-entropy. The model itself does not softmax.
- Default dimensions are `input_channels=10` (five values plus five mask channels), hidden width 32, five classes and dropout 0.20. The default parameter count is 11,265.

### 4.2 Dynamic availability subclass: `MaskedGRUGNN`

**Source file:** `ai/models/gru_gnn_masked.py` (227 lines in the supplied source bundle).

### Changes

- Added `build_masked_aggregations(adjacency, node_available)` for per-sample incoming and outgoing normalized adjacency tensors.
- Added `MaskedGRUGNN`, subclassing the existing `GRUGNN` rather than changing the original class.
- Availability is derived from the explicit observation mask, not from imputed numeric values.
- Edges are active only if both endpoint nodes are available for the current sample.
- Embeddings for unavailable nodes are zeroed before graph passing and re-zeroed after every graph layer.
- Raises if any root-cause candidate service has no telemetry in a sample.
- Retains the base model's trainable parameter/checkpoint layout; default masked model count was validated as 11,265 parameters.

### 4.3 Graph-free temporal baseline: `GRUOnly`

**Source:** `ai/models/gru_only.py`.

The exact terminal source was supplied after the first documentation bundle. `GRUOnly` implements the graph-removal control:

- same input shape and observation-mask concatenation convention as `GRUGNN`;
- same shared one-layer, unidirectional GRU per node and learned temporal attention/pooling;
- same temporal dropout and shared node-scoring MLP;
- no adjacency input, graph buffers, graph layers, or cross-node messages;
- selects the same five candidate nodes in the same output order;
- supports an explicit classifier width for parameter matching.

The standard baseline uses hidden width 32 and has 4,801 parameters. The parameter-matched baseline uses hidden width 53 and classifier width 16 and has 11,269 parameters, compared with 11,265 for `GRUGNN`/`MaskedGRUGNN`.

### 4.4 Unit-test coverage

`ai/tests/test_gru_gnn_masked.py` includes tests for:

- all nodes available: masked model agrees with the original graph model;
- masking Redis disables its incident edge;
- arbitrary values in an unobserved Redis input cannot change logits;
- a batch can contain samples with different Redis availability;
- an unavailable root-cause candidate is rejected;
- checkpoint/parameter layout matches the base GNN;
- backward propagation produces finite gradients.

The first documentation source archive omitted `ai/models/gru_gnn.py`, but its exact terminal contents were subsequently supplied. The source-level architecture is recorded in `ai/docs/models/NEURAL_MODEL_IMPLEMENTATION_REFERENCE.md`.

## 5. 2026 training runners

### 5.1 Masked graph runner

`ai/scripts/training/train_gru_gnn_masked_2026.py` (1,249 lines).

- Loads the prepared 2026 raw tensors, masks, labels, feature mask, adjacency, and manifests.
- Validates campaign case counts, repetition IDs, class balance, and tensor/mask contract.
- Uses 10 outer folds for anomaly and 20 for SLA failure.
- Splits each outer training set into three grouped inner validation splits.
- Uses the shared raw-data `prepare_inner_split` preprocessing method to prevent inner-validation leakage.
- Selects epochs using case-weighted mean inner validation loss.
- Refits a fresh model on the full outer training group and evaluates each held-out repetition once.
- Stores fold checkpoints, training histories, validation/selection histories, pooled predictions, results, metadata, and input hashes in unique UTC-stamped directories.
- Requires explicit acknowledgement of the unassessed silent anomaly IDs if anomaly training is selected; all 300 are retained.

Default 2026 settings: hidden width 32, two graph layers, dropout 0.20, AdamW LR 0.001, weight decay 0.0001, batch size 8, max epochs 80, gradient clipping 1.0, seed 20261226, four threads, deterministic algorithms requested.

### 5.2 GRU-only baseline runner

`ai/scripts/training/train_gru_baselines_2026.py` (777 lines).

- Reuses the validated 2026 campaign loader/fold planner and shared preprocessing.
- Supports `gru_only` (hidden width 32, 4,801 parameters) and `gru_only_matched` (hidden width 53, classifier width 16, 11,269 parameters).
- Enforces the expected parameter count at model construction and before running.
- Uses the same data, folds, optimizer, seed schedule, epoch-selection and evaluation protocol as the masked GNN run.

### 5.3 Standard static-graph runner

`ai/scripts/training/train_gru_gnn_standard_2026.py` (1,249 lines).

- Separate runner for unmasked standard `GRUGNN` on the same 2026 data and grouped-CV pipeline.
- Its dry-run passed both campaigns and all 30 outer folds against real prepared data.
- Standard and masked model state-dict structures were confirmed identical; both have 11,265 parameters at the default configuration.
- The separate runner package was saved as `~/Downloads/standard-grugn-ablation-2026.tar.gz`, SHA-256 `b52b93cc2306b72f188d40b4e3abaabbc9d7a5b9a91614f6e9387ad791672b4d`.
- **No training run was completed with this runner.** The follow-up attempt to use Google Colab free GPU returned a CPU-only PyTorch runtime after free compute allowance was exhausted. This runner must not be described as a trained static-GNN baseline.

### 5.4 Earlier RE2 runners and protocols

- `ai/scripts/training/train_gru_gnn.py` — original leakage-aware RE2-OB nested grouped-CV runner and shared preprocessing/metrics utilities.
- `ai/scripts/training/train_gru_only.py` — graph-removal baseline runner for the earlier RE2-OB protocol.
- `ai/docs/training/GRUGNN_TRAINING_PROTOCOL.md` — RE2-OB training/evaluation procedure.
- `ai/docs/training/GRUGNN_TRAINING_RUNNER_README.md` — runner installation and dry-run instructions.
- `ai/docs/training/GRU_ONLY_ABLATION_PROTOCOL.md` — graph-removal ablation design.
- `ai/docs/training/GRU_ONLY_PARAMETER_MATCHED_PROTOCOL.md` — parameter-matched baseline design.

## 6. Evaluation and audit scripts

| File | Function | Output/evidence |
|---|---|---|
| `ai/scripts/evaluation/compare_2026_models_paired.py` | Validates exact case/fold/label alignment and performs paired fold-cluster bootstrap + exploratory fold sign-flip tests with Holm correction | `ai/data/experiments/paired_model_comparison_2026/20261227T115206Z/` |
| `ai/scripts/evaluation/summarize_multiseed_robustness_2026.py` | Validates all model/seed/campaign runs and computes mean, sample SD, min/max and paired seed differences | `ai/data/experiments/multiseed_robustness_2026/20261227T232536Z/` |
| `ai/scripts/evaluation/run_missing_node_inference_ablation_2026.py` | Re-evaluates same masked checkpoints with dynamic masking and static graph/no masking | `ai/data/experiments/missing_node_inference_ablation_2026/20261228T002503Z/` |
| `ai/scripts/datasets/audit_online_boutique_silent_cases.py` | Compares target/frontend metrics across baseline, injection and recovery; joins Kubernetes chaos events | `ai/data/processed/online_boutique_2026/silent_case_audit/` |

## 7. Multi-seed execution and cloud constraints

Four seeds were used for each of three models and two campaigns: `17`, `42`, `123`, and `2027`. The 24 resulting runs were validated as complete and imported locally. A cloud transfer package was hash-checked, and its 1,714-file SHA-256 manifest was verified before import; 20 campaign run directories were present and no overwrite collisions were reported.

Actual `per_seed_metrics.csv` metadata shows 20 of 24 training runs on CUDA and 4 on CPU:

- seed 17 MaskedGRUGNN anomaly/failure: CPU, PyTorch `2.16.0+cpu`;
- seed 17 ordinary GRUOnly anomaly/failure: CPU, PyTorch `2.16.0+cpu`;
- seed 17 matched GRUOnly and all seed 42/123/2027 model/campaign runs: CUDA, PyTorch `2.14.1+cu130`.

This differs from the generated `REPORT.md` header that says `Training device: CUDA`; the CSV metadata is the authoritative per-run evidence. Document the mixed environment when discussing across-seed robustness.

The per-seed run directories recorded in `per_seed_metrics.csv` are:

| Model | Seed | Run directory timestamp |
|---|---:|---|
| MaskedGRUGNN | 17 | `20261227T115630Z` |
| MaskedGRUGNN | 42 | `20261227T182151Z` |
| MaskedGRUGNN | 123 | `20261227T185237Z` |
| MaskedGRUGNN | 2027 | `20261227T194427Z` |
| GRUOnly | 17 | `20261227T144623Z` |
| GRUOnly | 42 | `20261227T183014Z` |
| GRUOnly | 123 | `20261227T191119Z` |
| GRUOnly | 2027 | `20261227T195313Z` |
| GRUOnly matched | 17 | `20261227T175943Z` |
| GRUOnly matched | 42 | `20261227T184752Z` |
| GRUOnly matched | 123 | `20261227T192844Z` |
| GRUOnly matched | 2027 | `20261227T200447Z` |

Each run directory contains separate `anomaly` and `failure` campaign results. The primary paired seed-`20261226` comparison used these campaign runs, as recorded in `compare_2026_models_paired.py`:

| Model | Anomaly run | Failure run |
|---|---|---|
| MaskedGRUGNN | `20261226T174557Z` | `20261226T153414Z` |
| GRUOnly | `20261226T200234Z` | `20261226T200234Z` |
| GRUOnly matched | `20261226T230401Z` | `20261226T230401Z` |

The multi-seed transfer archive was `~/Downloads/multiseed-cloud-results-20261227T201747Z.zip`, SHA-256 `ae4932147b54b6927eb23c0611d565b5279e91d778be0b5e37b4831954271ecf`. The 1,714-file SHA-256 manifest was verified before import; 20 campaign run directories were present and no overwrite collisions were reported. The Colab source package was `~/Downloads/verified-recovery-colab-20261227T192722Z.tar.gz`, SHA-256 `992989827bea9b25d35b811833e4d95fa1ed83abee05a1ad9500829799d64c5a`.

The Google Colab GPU environment was a free Tesla T4 (reported 15.36 GB VRAM) with PyTorch `2.14.1+cu130`. The free compute allowance was exhausted and a later runtime restarted as CPU-only. No paid GPU was used. No additional training is currently planned to finish the documented model evaluation.

## 8. Silent-injection audit implementation history

### 8.1 Initial screen

The first metric/event screen (output `20261228T003550Z`) reported 248 `possible_observable_metric_shift` and 52 `inconclusive_metric_coverage`. It did not find any `no_large_shift_detected_by_screen` cases. That output was superseded after a parsing issue was found.

### 8.2 Parsing correction

The original code at the metric-feature loop used:

```python
base_name = key.rsplit("_", 1)[-1]
```

This misparsed compound keys `latency_50` and `latency_90` as `50` and `90`. It caused those latency features not to be recognized as fault-relevant target/frontend metrics. The script was corrected to strip the full known prefix:

```python
base_name = (
    key[len("frontend_"):] if key.startswith("frontend_")
    else key[len(service) + 1:]
)
```

The pre-correction script was compared with the corrected version before finalizing this audit. Its only source difference was the `base_name` extraction: the old `key.rsplit("_", 1)[-1]` retained only the text after the final underscore, while the corrected code strips the full service prefix. The temporary backup was removed after this comparison. The corrected output is `20261228T004728Z` and is the authoritative screen in this investigation.

### 8.3 Corrected screen

The corrected output contains 300 case rows and 3,600 metric-feature rows:

- 256 possible observable metric shifts;
- 44 no-large-shift candidates;
- zero inconclusive-coverage cases.

The threshold is exploratory: absolute median percentage change of at least 20%, or absolute robust z-score of at least 3 using the baseline MAD scale, or a new nonzero error p95 where baseline error p95 is zero. The screen also checks target service and selected frontend features relevant to the case's fault type. It does not define author-confirmed silence.

### 8.4 Follow-up telemetry audit

The 44 candidates were checked using timestamp-indexed trace/log/event files in the original 2026 archive. Outputs include:

- `silent_case_trace_log_audit/20261228T005153Z/phase_summary.csv` (132 rows, 44 × 3 phases);
- `service_activity.csv` (1,452 rows, 44 × 3 × 11 services);
- `target_trace_operations.csv`;
- `silent_case_trace_log_rate_audit/case_activity_rates.csv`;
- `case_trace_outcomes_20261228T005704Z.csv`;
- status check CSVs;
- trace correlation and recovery log/event exports under `trace_correlation_investigation/`.

The candidate list was then checked for other independent chaos experiments and for pod lifecycle/health events. Seven candidates had a distinct non-target Chaos object in at least one of the three observation windows. Lifecycle reconstruction computed exact overlap seconds and is recorded in `chaos_lifecycle_overlap_20261228.csv`.

The complete methodology and interpretation are in [the silent-injection investigation](../datasets/online-boutique-2026/SILENT_INJECTION_INVESTIGATION.md).

## 9. Reproduction and validation command templates

The following are the runner interfaces and validation invocations represented by the supplied source. They are command templates, not a claim that every listed invocation was used verbatim for every completed run. The actual `run_config.json`/`run_metadata.json` in each local run directory is authoritative for launch arguments and runtime details.

Dataset preparation (requires both 2026 source archives, graph source, prepared RE2-OB raw tensor for duplicate checking, and a new output path):

```bash
python ai/scripts/datasets/prepare_online_boutique_2026_data.py \
  --archive-dir ai/data/external_compatibility_audit/online-boutique-2026-zenodo-22942816 \
  --graph <authoritative-online-boutique-graph.json> \
  --re2-dir <prepared-re2-ob-directory> \
  --output ai/data/processed/online_boutique_2026/<new-utc-run-id>
```

Masked graph runner validation/training interface:

```bash
python ai/scripts/training/train_gru_gnn_masked_2026.py --dry-run --campaign both --allow-unassessed-anomaly-cases
# Full training uses the same command without --dry-run and with the requested device option.
```

GRU-only baseline validation/training interface:

```bash
python ai/scripts/training/train_gru_baselines_2026.py --model gru_only --campaign both --dry-run --allow-unassessed-anomaly-cases
python ai/scripts/training/train_gru_baselines_2026.py --model gru_only_matched --campaign both --dry-run --allow-unassessed-anomaly-cases
```

Standard static-graph runner validation:

```bash
python ai/scripts/training/train_gru_gnn_standard_2026.py --dry-run --campaign both --allow-unassessed-anomaly-cases
```

Evaluation and audit scripts (these scripts read existing runs and create new timestamped analysis outputs):

```bash
python ai/scripts/evaluation/compare_2026_models_paired.py --repo . --bootstrap 20000
python ai/scripts/evaluation/summarize_multiseed_robustness_2026.py
python ai/scripts/evaluation/run_missing_node_inference_ablation_2026.py
python ai/scripts/datasets/audit_online_boutique_silent_cases.py
```

Masked model test module:

```bash
python -m unittest ai.tests.test_gru_gnn_masked -v
```

The source bundle does not include all of the original terminal transcripts or per-run configuration JSONs. Preserve those from the local working tree when a full reproducibility appendix is written.

## 10. Test files present in the source bundle

- `ai/tests/test_gru_gnn.py`
- `ai/tests/test_gru_gnn_masked.py`
- `ai/tests/test_gru_only.py`
- `ai/tests/test_train_gru_gnn.py`
- `ai/tests/test_train_gru_only.py`

The source bundle proves the test modules exist. Specific pass/fail claims should only be made when a recorded test output exists. The project-session record confirms dry-run/validation work for the 2026 masked and standard runners; preserve the actual terminal logs if they are needed for final reproducibility evidence.

## 11. Git state at the documentation snapshot

The Git status supplied immediately before the documentation bundle was created showed:

- branch `feature/vr-pie-dataset-pipeline`;
- no staged files;
- no unstaged modifications to tracked files;
- AI implementation files and selected root text files appearing as untracked.

Untracked paths included:

- `PARAMETER_MATCHED_README.txt`, `README_INSTALL.txt`, `SHA256SUMS.txt`;
- `ai/models/gru_gnn_masked.py`;
- dataset scripts including the 2026 preparation and silent audit scripts;
- `ai/scripts/evaluation/`;
- 2026 training runners;
- `ai/tests/test_gru_gnn_masked.py`.

No add/commit/push was performed as part of the documentation review. Keep this as a historical snapshot; re-run `git status --short --branch` before any later staging. Do not stage all of `ai/` blindly, because local `ai/data/` has important ignored contents and the AI source state is intentionally preserved from the local tree.

## 12. Final documentation status and remaining limitations

### 12.1 Evidence collected

The following items previously listed as documentation gaps have now been inspected and incorporated into the technical record:

1. `preparation_summary.json`, including source archive identities and hashes, campaign composition, label maps, tensor contract, preprocessing boundary, and duplicate audit.
2. The Online Boutique v0.10.7 graph in CSV, DOT, JSON, and Markdown forms, including all 11 nodes and 15 directed dependencies.
3. Prepared anomaly and failure arrays, observation masks, feature mask, labels, adjacency, edge index, and case manifests. Shapes, dtypes, observation counts, and SHA-256 hashes are recorded in the dataset provenance document.
4. The anomaly, SLA-failure, and combined case manifests.
5. Multi-seed run configurations and metadata, reconciled against the per-seed results and aggregate summary.
6. Paired comparisons, four-seed results, missing-node inference ablation, and silent-injection investigation.
7. The local unit-test run: 38 tests passed.

Detailed records are linked from `ai/docs/project/README.md`.

### 12.2 Remaining limitations

- A complete checkpoint and training-history inventory has not been assembled as a separate appendix. The run-provenance record identifies completed evaluation directories and inspected metadata.
- Source archive names and hashes are recorded in the preparation summary. The original provider README and a separate copy of its published checksum file are not included in the current documentation package.
- A single complete terminal transcript covering every preparation, dry-run, training, test, and validation command has not been assembled.
- CUDA/Colab run metadata records `repository_revision: null`. Completed local CPU runs record a Git revision.
- The 50 author-reported silent anomaly identities remain unresolved. All 300 anomaly cases were retained with `signal_status=not_individually_assessed`.
- Full standard static-GRUGNN training was not completed. Its separate runner passed dry-run validation. The missing-node inference ablation reused MaskedGRUGNN checkpoints and is not a trained standard-GRUGNN baseline.
- Four-seed aggregates are descriptive robustness statistics, not formal significance tests.

### 12.3 Final validation record

The following command completed successfully with 38 tests passing:

    PY="$HOME/.cache/verified-recovery/rcaeval-audit-venv/bin/python"
    "$PY" -m unittest discover -s ai/tests -p 'test_*.py' -v

Repository status must be checked again before staging. AI source files, selected scripts, tests, and documentation remain untracked. Do not stage all of `ai/` blindly. Preserve ignored `ai/data/` contents and existing experiment outputs. No commit or push was performed as part of this documentation review.
