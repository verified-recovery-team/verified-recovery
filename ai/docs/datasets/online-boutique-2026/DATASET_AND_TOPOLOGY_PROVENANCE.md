# Online Boutique 2026 — Dataset and Topology Provenance Addendum

**Documentation revision:** Addendum v3\
**Prepared-data snapshot:** `20261225T230336Z`\
**Application graph:** Google Online Boutique `v0.10.7`\
**Preparation result:** `RAW_DATA_PREPARATION_PASSED`

This addendum records the exact prepared-data contract, source and artifact checksums, dependency-graph evidence, and interpretation constraints established by the local preparation output. It supplements the broader Verified Recovery AI technical record; it does not replace model or experiment documentation.

## 1. Dataset source and campaign composition

The data source is Zenodo record [22942816](https://zenodo.org/records/22942816). The two source archives were retained as separate campaigns:

| Campaign | Source archive | Cases | Source archive SHA-256 |
|---|---|---:|---|
| Anomaly injections | `ob_online_boutique.zip` | 300 | `ab7edad03c782b192ab80af002c0d5e79ba7b4305481c4a87011df1c2c846b8d` |
| SLA failures | `ob_online_boutique_failure.zip` | 100 | `7a5173deea04fb66cad1b78daf196f7b6b0a2b8cbf9502cdab0ae76e0e2283a4` |
| **Total** | Two distinct archives | **400** | — |

The preparation output explicitly records `campaigns_kept_separate: true`. The combined `case_manifest.csv` indexes all 400 cases while the campaign-specific arrays, labels, masks, and manifests remain separate.

### 1.1 Anomaly campaign

- 300 cases: 60 for each candidate root-cause service.
- Five candidate root-cause services: `checkoutservice`, `currencyservice`, `emailservice`, `productcatalogservice`, and `recommendationservice`.
- Six fault types: `cpu`, `delay`, `disk`, `loss`, `mem`, and `socket`; 50 cases per fault type.
- Selected metric-file count per case: one file for 183 cases; two files for 117 cases.
- Preparation-summary `mean_observed_fraction`: `0.9989677777777778`.
- 300 unique case fingerprints; no within-campaign duplicate fingerprints were reported.

### 1.2 SLA-failure campaign

- 100 cases: 20 for each of the same five candidate root-cause services.
- One fault label, `failure`, across all 100 cases.
- Selected metric-file count per case: one file for 55 cases; two files for 45 cases.
- Preparation-summary `mean_observed_fraction`: `0.98154`.
- No within-campaign duplicate fingerprints were reported.

### 1.3 Duplicate audit

The preparation summary reports:

| Check | Exact matches |
|---|---:|
| Within anomaly campaign | 0 |
| Within failure campaign | 0 |
| Between campaigns | 0 |
| Against RCAEval RE2 | 0 |

These are the preparation pipeline's reported fingerprint/duplicate-audit results. They do not establish that the two benchmarks have identical collection protocols or that their metrics should be pooled.

## 2. Tensor and observation contract

Each campaign is stored as an independent `float32` tensor with shape `[cases, 120, 11, 5]`.

| Dimension | Meaning | Values / size |
|---|---|---|
| Cases | Separate campaign samples | 300 anomaly; 100 failure |
| Time | Fixed 1 Hz time window | 120 samples |
| Nodes | Ordered application graph nodes | 11 |
| Features | Ordered telemetry channels | 5 |

**Feature order:** `cpu`, `mem`, `latency_50`, `latency_90`, `workload`.

**Node order (also the graph's indexed node order):**

0. `adservice`
1. `cartservice`
2. `checkoutservice`
3. `currencyservice`
4. `emailservice`
5. `frontend`
6. `paymentservice`
7. `productcatalogservice`
8. `recommendationservice`
9. `shippingservice`
10. `redis-cart`

### 2.1 Time-window definition

Each sample covers the injection-relative interval **injection start −60 seconds through injection start +59 seconds**, sampled at one-second intervals. The 120-step window therefore includes 60 seconds before the injection start and 60 samples beginning at the injection start. This is an offline diagnosis dataset with post-injection evidence; it is not a pre-fault prediction dataset.

### 2.2 Raw values and masks

- `X_raw_anomaly.npy` and `X_raw_failure.npy` retain raw values; the preparation summary records `raw_values_converted: false`.
- Missing source values remain `NaN` in the raw arrays.
- The per-case `observation_mask_*` arrays are true only where the source telemetry value is finite.
- `feature_mask.npy` is a static `[11,5]` service-feature availability mask. It has 50 true entries and five false entries.
- `redis-cart` has no telemetry for any of the five selected channels. Its five `feature_mask` entries are false, and all of its per-case observation-mask entries are false.
- The other ten nodes have all five selected feature channels marked available in the static feature mask. Their per-case observation masks can still contain missing individual values.

### 2.3 Coverage denominator — important distinction

The preparation summary's `mean_observed_fraction` is calculated over the ten telemetry-bearing services, excluding the five structurally unavailable Redis channels. The raw array mask counts include all 11 graph nodes. These are different denominators and must not be presented as the same percentage.

| Campaign | Finite values / true mask entries | Full tensor size | Full-tensor mask density | Non-Redis denominator | Non-Redis coverage |
|---|---:|---:|---:|---:|---:|
| Anomaly | 1,798,142 | 1,980,000 | 90.8153% | 1,800,000 | 99.8968% |
| SLA failure | 588,924 | 660,000 | 89.2309% | 600,000 | 98.1540% |

The full-tensor denominator includes `redis-cart`, accounting for exactly 180,000 unavailable feature-time cells in the anomaly tensor and 60,000 in the failure tensor. Remaining missing values are 1,858 in anomaly and 11,076 in failure. The non-Redis coverage values reconcile with the preparation summary.

Do not interpret the lower full-tensor density as a general failure of source telemetry collection: most of the difference is the deliberately represented Redis node with no matching telemetry channels.

## 3. Labels and manifests

### 3.1 Root-cause labels

| Label | Root-cause service |
|---:|---|
| 0 | `checkoutservice` |
| 1 | `currencyservice` |
| 2 | `emailservice` |
| 3 | `productcatalogservice` |
| 4 | `recommendationservice` |

### 3.2 Fault-type labels

| Label | Fault type |
|---:|---|
| 0 | `cpu` |
| 1 | `delay` |
| 2 | `disk` |
| 3 | `loss` |
| 4 | `mem` |
| 5 | `socket` |
| 6 | `failure` |

The anomaly campaign uses fault labels 0–5. The failure campaign uses label 6 for all cases.

### 3.3 Manifest artifacts

| File | Rows | Purpose |
|---|---:|---|
| `anomaly_case_manifest.csv` | 300 | Anomaly injection metadata and labels |
| `failure_case_manifest.csv` | 100 | SLA-failure metadata and labels |
| `case_manifest.csv` | 400 | Combined case index across both campaigns |

The three manifests share these 18 columns:

`case_id`, `campaign`, `source_archive`, `case_file`, `root_cause`, `label`, `fault_type`, `fault_type_label`, `repetition`, `injection_id`, `injection_start_epoch_s`, `injection_end_epoch_s`, `injection_duration_seconds`, `duration_over_900_seconds`, `window_start_epoch_s`, `window_end_epoch_s`, `observed_value_fraction`, `signal_status`.

Case IDs are campaign-prefixed, for example `anomaly:injection_productcatalogservice_delay_4.txt` and `failure:failure_productcatalogservice_70.txt`.

## 4. Silent anomaly limitation

The source README reports 50 silent anomaly injections but does not publish their individual case IDs. The preparation output records:

- `author_reported_count: 50`;
- `individual_case_ids_published_in_readme: false`;
- `excluded_automatically: 0`;
- anomaly case status: `not_individually_assessed`.

Therefore:

1. All 300 anomaly cases remain in the prepared dataset and the experiment population unless a later, explicitly documented protocol says otherwise.
2. The 44 cases identified by the separate local signal-screening investigation are candidate cases, not the author's exact 50 silent IDs.
3. Do not claim that 350 cases have been individually verified as usable.
4. Do not relabel, delete, or exclude cases solely because the author-reported 50 identities are unavailable.

The silent-case investigation and its trace/log audit remain documented separately in `SILENT_INJECTION_INVESTIGATION.md`.

## 5. Preprocessing and experiment boundary

At this raw-preparation stage:

- folds had not yet been created (`folds_created: false`);
- normalization had not been applied (`normalization_applied: false`);
- raw values were preserved;
- the stated reason was to fit imputation and normalization statistics inside each campaign's training folds only;
- training had not yet started at the time of this preparation snapshot (`training_started: false`);
- the original RE2 data was not modified.

This describes the state of the prepared-data artifact at creation time. It does not mean later training runs were never conducted. The training/evaluation documentation records the later grouped cross-validation and fold-local preprocessing protocol.

## 6. Application dependency graph

The graph represents Google Online Boutique `v0.10.7` in namespace `default`. It was generated at `2026-12-22T03:43:29+00:00` from pairing source `otel-step6-pairing-results-20261222-031955.json`.

| Graph property | Value |
|---|---:|
| Nodes | 11 |
| Architecture-defined gRPC dependencies | 14 |
| Architecture-defined datastore dependencies | 1 |
| Total directed edges | 15 |
| Load generator | Excluded |

The direction is **caller/source → dependency/target**. For the model adjacency convention, `A[u,v] > 0` means node `u` calls or depends on node `v`.

### 6.1 Directed edges and trace-pairing evidence

The table below lists all 15 architecture-defined edges. Pair counts refer to exact client/server span pairs found by the graph-construction audit, not to the truth of the architecture edge.

| Source / caller | Target / dependency | Type | Pairing status | Exact pairs / client spans | Audit detail |
|---|---|---|---|---:|---|
| `frontend` | `adservice` | gRPC | unpaired | 0 / 259 | 259 client spans; no target server span in trace |
| `frontend` | `cartservice` | gRPC | unpaired | 0 / 394 | 394 client spans; no target server span in trace |
| `frontend` | `checkoutservice` | gRPC | confirmed | 16 / 16 | 52 target server spans captured |
| `frontend` | `currencyservice` | gRPC | unpaired | 0 / 1,314 | 1,301 same-trace but unlinked; 13 with no target server span |
| `frontend` | `productcatalogservice` | gRPC | partially observed | 2,047 / 2,065 | 18 client spans without target server span |
| `frontend` | `recommendationservice` | gRPC | partially observed | 309 / 316 | 7 client spans without target server span |
| `frontend` | `shippingservice` | gRPC | unpaired | 0 / 91 | 91 client spans; no target server span in trace |
| `checkoutservice` | `cartservice` | gRPC | unpaired | 0 / 32 | 32 client spans; no target server span in trace |
| `checkoutservice` | `currencyservice` | gRPC | unpaired | 0 / 49 | 49 same-trace but unlinked |
| `checkoutservice` | `emailservice` | gRPC | confirmed | 16 / 16 | 88 target server spans captured |
| `checkoutservice` | `paymentservice` | gRPC | unpaired | 0 / 16 | 16 same-trace but unlinked |
| `checkoutservice` | `productcatalogservice` | gRPC | confirmed | 33 / 33 | 2,458 target server spans captured |
| `checkoutservice` | `shippingservice` | gRPC | unpaired | 0 / 32 | 32 client spans; no target server span in trace |
| `recommendationservice` | `productcatalogservice` | gRPC | confirmed | 309 / 309 | 2,458 target server spans captured |
| `cartservice` | `redis-cart` | datastore | not evaluated by gRPC tracing | n/a | Architecture/evidence note: cart data is stored in Redis |

The graph-level trace-observation summary is eight `unpaired`, four `confirmed`, two `partially_observed`, and one `not_evaluated_by_grpc_tracing` edge. This totals 15 edges.

### 6.2 Interpretation rules

- Every listed edge is marked `architecture_defined: true`. An `unpaired` observation status does **not** mean the dependency does not exist.
- `confirmed` means exact client/server span pairing was obtained for the observed calls used by this audit.
- `partially_observed` means some client calls paired while others did not.
- `unpaired` can include either calls for which the target server span was absent from the trace or same-trace spans that could not be linked by the audit's pairing keys. These conditions are kept separate in the raw counters.
- `cartservice → redis-cart` is a datastore relationship and was not evaluated by gRPC span pairing.
- Captured target-server-span totals are reported per edge and may overlap across dependencies. They should not be summed as a count of unique spans.
- The graph is a hybrid of architecture-defined topology and observed trace-pairing diagnostics. It is not a claim that every edge was empirically paired in the captured trace sample.

## 7. Prepared artifact inventory and integrity

Prepared-data directory:

`ai/data/processed/online_boutique_2026/20261225T230336Z/`

### 7.1 Array shapes and dtypes

| Artifact | Shape | dtype |
|---|---|---|
| `X_raw_anomaly.npy` | `[300,120,11,5]` | `float32` |
| `X_raw_failure.npy` | `[100,120,11,5]` | `float32` |
| `observation_mask_anomaly.npy` | `[300,120,11,5]` | `bool` |
| `observation_mask_failure.npy` | `[100,120,11,5]` | `bool` |
| `feature_mask.npy` | `[11,5]` | `bool` |
| `adjacency.npy` | `[11,11]` | `float32` |
| `edge_index.npy` | `[2,15]` | `int64` |
| `labels_anomaly.npy` | `[300]` | `int64` |
| `labels_failure.npy` | `[100]` | `int64` |
| `fault_type_labels_anomaly.npy` | `[300]` | `int64` |
| `fault_type_labels_failure.npy` | `[100]` | `int64` |

The prepared directory also contains `graph.json`, the three case manifests, and `preparation_summary.json`.

### 7.2 SHA-256 — prepared data files

| File | SHA-256 |
|---|---|
| `X_raw_anomaly.npy` | `8b6e1721a14c85730b00272c63b15d2c37795fa487d6bd06619041e7d76c9f6d` |
| `observation_mask_anomaly.npy` | `e883a0eaa94f19d3e99a01cebda7bed4a6b189a73fbfa24ddf361ac064503689` |
| `labels_anomaly.npy` | `01db0354cb4b69fb2eb11087c6006d86f2e3cf5f4b3179a175e0e7ca2e76d257` |
| `fault_type_labels_anomaly.npy` | `174e2474239b34b28243b47442e9a6fce3c74dba74b9c520d66e6c4c58f8da39` |
| `anomaly_case_manifest.csv` | `e0dfcafd57581566a246c725734d1f24cb6a999b3887095cfd9228cbefb39187` |
| `X_raw_failure.npy` | `98e2b3ae614e836b26001ecf1ce4f1e92a66329d4e3b3038ff5538b2f691592f` |
| `observation_mask_failure.npy` | `a9624e80f6148c3274d2048c6942741a5f69f1d9a0a6cccc9127217cc0746489` |
| `labels_failure.npy` | `5fd081e88db9b46915faa698891175b311d63f530df1436457518d06f26bc019` |
| `fault_type_labels_failure.npy` | `fe54abeb263ddcaf5f3ff1b9c4e72f96e90319f67efc1e63423026be1e74f41c` |
| `failure_case_manifest.csv` | `6aa70047f339cb1607049b99232bd7fbc329b5f4ecf523d06e68d3eb1dd14cba` |
| `feature_mask.npy` | `d1db52e6fe37deeb157cfb564bbe2ab3f974715dba1b43f8479cb6eb7d2ce135` |
| `adjacency.npy` | `675b3c376357ec6be0ad0b89267b8671e89b0c102a20d496e7d39755df6ea4b8` |
| `edge_index.npy` | `0f587ce262c014d1a5204a35ccafe65237e33efad92440d143e5f51bbe61bbcc` |
| `graph.json` | `c7273a0de861b6bff6a96d8e9807bb3d7eec3f232773c1ee24cca078ff0c9ae7` |
| `case_manifest.csv` | `29d6931ebcfd02a9f4e4f26984ef3c1c6ca685b4e4dfe3bfd939ba962d325934` |
| `preparation_summary.json` | `da3745f18318e9c6a3d59f38f0d7a88d43b5fd56960cc0427f137ddf3e61c2af` |

The 15 non-summary data-artifact entries above are listed in the preparation summary's `artifacts_sha256` object; the preparation-summary file's own checksum was separately printed by the local SHA-256 inventory command.

### 7.3 SHA-256 — graph documentation files

| File | SHA-256 |
|---|---|
| `ai/graphs/online-boutique-v0.10.7-dependency-graph.csv` | `bb4392db307e5553259fe45b20fc3ee751d92540955f8fd8a8c09034737b0e97` |
| `ai/graphs/online-boutique-v0.10.7-dependency-graph.dot` | `32cbad81a077e27f438541f44bad9ab3b07e60ebd319793020c54992827b8014` |
| `ai/graphs/online-boutique-v0.10.7-dependency-graph.json` | `10649d7f5e06c00c49a69807e0f39500f7e35f8ec2a3a78f8d667ba68e1e3aef` |
| `ai/graphs/online-boutique-v0.10.7-dependency-graph.md` | `b53cc361f3ccb0ba3be3a3003f871f17ac17baa6b11df0a80636db56d8a2a06d` |

The prepared-data directory and graph-file hashes above are recorded from the local preparation summary and the subsequent local checksum inventory. Recompute locally before using them as a release-time integrity check.

## 8. Provenance status and remaining limitations

### 8.1 Inspected and recorded

The preparation and graph evidence has now been inspected from the authoritative local working tree.

- `preparation_summary.json` reports `RAW_DATA_PREPARATION_PASSED` and identifies both source archives and their SHA-256 hashes.
- The preparation summary records 300 anomaly cases and 100 SLA-failure cases, with campaigns kept separate.
- Prepared arrays were reloaded and validated. Their shapes, dtypes, observation-mask counts, feature-mask values, and SHA-256 hashes are recorded in this document and `ARTIFACT_SHA256SUMS.txt`.
- The anomaly, failure, and combined manifests were inspected, including their columns and representative records.
- The graph source was inspected in JSON and its CSV, DOT, and Markdown representations. It contains 11 nodes, 14 architecture-defined gRPC dependencies, and one datastore dependency: 15 directed edges in total.
- Graph and prepared-artifact hashes were recorded from the local checksum inventory.
- Experiment configurations and run metadata were inspected and reconciled in `ai/docs/experiments/MULTISEED_RUN_PROVENANCE.md`.
- Four-seed metrics were checked against per-seed CSV results and aggregate JSON in `ai/docs/experiments/ONLINE_BOUTIQUE_2026_MULTI_SEED_RESULTS_AUDIT.md`.

### 8.2 Coverage and missing-node interpretation

The Redis-cart node has no telemetry in these prepared campaigns. Its five feature-mask values are false, and its telemetry observations are unavailable.

Coverage percentages must state their denominator. The all-node observation fraction includes Redis, while the telemetry-bearing-service fraction excludes this structurally unavailable node. These percentages are not interchangeable.

The graph's trace status describes client/server span pairing. An `unpaired` dependency remains architecture-defined; it does not mean the dependency is absent. The graph distinguishes confirmed, partially observed, unpaired, and not-evaluated-by-gRPC-tracing statuses.

### 8.3 Remaining limitations

- Dataset authors report 50 silent anomaly cases but do not publish their identities. The local screening investigation identified 44 candidates, not the exact author-reported set. No case was removed or relabelled as author-confirmed silent. All 300 anomaly cases remain in the prepared data and are marked `not_individually_assessed`.
- The original provider README and an independently archived copy of its checksum publication are not included in this project documentation package. Source archive names and hashes are retained in `preparation_summary.json`.
- Prepared-artifact hashes establish integrity at the time of inventory. Recompute checksums against local files before any release or transfer.
- A complete checkpoint/history inventory and a complete terminal transcript are outside the scope of this dataset record. Run-level configurations, metadata, aggregate metrics, and per-seed results are documented in the experiment records.
- This document describes raw data preparation and provenance. It does not imply global model preprocessing: imputation and normalization remain training-fold-only operations.
