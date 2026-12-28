# Verified Recovery — AI technical record

**Document status:** Working technical record; continue updating as the project develops.\
**Source snapshot:** `verified-recovery-docs-source-20261228T010938Z.tar.gz`, supplemented by project-session notes.\
**Primary AI objective:** root-cause service ranking for microservice incidents using service-level telemetry and a directed service-dependency graph.

---

## 1. Purpose and problem formulation

Verified Recovery's AI component is a microservice root-cause analysis (RCA) system. Given a time window of telemetry from an Online Boutique deployment, the model ranks the five services eligible to be the root cause:

- `checkoutservice`
- `currencyservice`
- `emailservice`
- `productcatalogservice`
- `recommendationservice`

The input is a sequence of service-aligned telemetry observations plus the service dependency graph. The output is one logit/score per eligible root-cause service. Evaluation includes top-1 accuracy, top-3 accuracy, macro-F1, mean reciprocal rank (MRR), and per-class/confusion-matrix measures.

This is an **offline, window-based diagnosis task**. The 2026 input sequence covers the 60 seconds before injection and the 60-second interval beginning at injection (`injection-60s` through `injection+59s`). It therefore contains post-injection evidence. Results must not be described as pre-fault prediction or as real-time diagnosis before the post-injection observations are available.

## 2. Application graph and telemetry schema

### 2.1 Graph

The Online Boutique graph used by the 2026 preparation code has 11 ordered nodes and 15 directed dependency edges. The node order embedded in the preparation script is:

1. `adservice`
2. `cartservice`
3. `checkoutservice`
4. `currencyservice`
5. `emailservice`
6. `frontend`
7. `paymentservice`
8. `productcatalogservice`
9. `recommendationservice`
10. `shippingservice`
11. `redis-cart`

The graph is directed. In the adjacency convention used by the masked model, `A[u, v]` represents the edge `u -> v`. The prepared graph artifacts include an adjacency matrix and an edge-index representation. The preparation script also checks the expected `cartservice -> redis-cart` relationship.

The supplied bundle does not include the graph CSV/DOT/JSON/Markdown source artifacts, so the full 15-edge list should be copied from the authoritative local graph files when the final report is assembled. Do not reconstruct the remaining edges from memory.

### 2.2 Features

Five telemetry channels are used for each service node:

- `cpu`
- `mem`
- `latency_50`
- `latency_90`
- `workload`

The 2026 raw tensor contract is `[cases, 120, 11, 5]`, with `float32` values. Each campaign has a separate raw tensor and observation mask. The five Redis channels are structurally unavailable in the 2026 archives. The preparation code preserves this as `NaN` in raw tensors and `False` in the corresponding observation mask; it does not manufacture zero-valued telemetry.

The 2026 model input uses ten channels after concatenating the five preprocessed telemetry-value channels and five observation-mask channels. The observation mask is retained separately as a boolean tensor and is also used by `MaskedGRUGNN` to determine node availability. The source metric archive also contains other measurements such as `diskio`, `error`, and `socket`; these extra measurements are useful in the silent-injection audit, but they are not additional input channels in the five-channel 2026 model tensor.

### 2.3 Root-cause and fault labels

The model predicts the five root-cause classes above. The 2026 anomaly campaign contains six fault types: `cpu`, `delay`, `disk`, `loss`, `mem`, and `socket`. The SLA-failure campaign uses the separate label `failure`; anomaly and failure campaigns remain independently evaluated.

## 3. Dataset lineage and provenance

### 3.1 RCAEval RE2-OB development benchmark

The earlier model and cross-validation protocol were developed around the RCAEval RE2-OB Online Boutique subset. The included protocol documentation describes 90 cases, five root-cause classes, six fault types, and three repetitions per service/fault combination. Each case uses the same 120-second window (`injection-60s` to `injection+59s`), 11 graph nodes, and five telemetry channels. Redis telemetry channels are structurally unavailable.

The prepared RE2-OB evaluation design holds out one complete repetition at a time:

- 3 outer folds;
- 60 training cases and 30 test cases per fold;
- each of the 90 cases is evaluated exactly once across pooled out-of-fold predictions.

Within each outer training set, the two remaining repetitions are used in both train/validation directions for epoch selection. The protocol fits imputation and normalization statistics using the current inner-training cases only.

The broader RCAEval acquisition audit recorded 735 indexed cases across the benchmark suites. The RE2-OB subset is a distinct dataset from the subsequently prepared 2026 Online Boutique campaigns. The two must not be conflated.

### 3.2 Online Boutique 2026 campaigns

The 2026 data source is Zenodo record [22942816](https://zenodo.org/records/22942816), DOI `10.5281/zenodo.22942816`. The local source archives recorded in the preparation code are:

- `ob_online_boutique.zip` — anomaly campaign;
- `ob_online_boutique_failure.zip` — SLA-failure campaign.

Prepared output path:

`ai/data/processed/online_boutique_2026/20261225T230336Z/`

Campaign composition:

| Campaign | Cases | Class construction | Outer folds |
|---|---:|---|---:|
| Anomaly | 300 | 5 services × 6 fault types × 10 repetitions | 10 |
| SLA failure | 100 | 5 services × 20 repetitions | 20 |
| **Total** | **400** | Campaigns kept separate | — |

For the anomaly campaign, each service has 60 cases and each fault type has 50. Each service/fault pair has 10 repetitions. The failure campaign contains 20 cases per root-cause service. The preparation code validates numeric failure IDs 1–100 and maps consecutive 20-ID blocks to services: checkoutservice 1–20, currencyservice 21–40, emailservice 41–60, productcatalogservice 61–80, and recommendationservice 81–100.

The preparation code validates archive CRCs, injection filename/metadata consistency, exact case counts, service/fault balance, repetition/ID ranges, non-overlapping injection intervals, required metric keys, one-second metric timestamps, exact tensor shape, and exact duplicate windows. It also checks that there are no exact raw-window duplicates within either new campaign, between the anomaly and failure campaigns, or against the prepared RE2-OB windows.

### 3.3 Author-reported silent anomaly cases

The 2026 source README reports that 50 of the 300 anomaly injections produced no observable change and says these cases occur mostly in `emailservice` and `recommendationservice`. The README does **not** enumerate the individual case IDs.

The preparation manifest therefore records `signal_status=not_individually_assessed` for all 300 anomaly cases. No case was automatically removed. All 300 anomaly cases remained in the model experiments. It is not valid to claim that 50 individually identified cases were excluded, or that 350 individually verified usable cases were established.

### 3.4 Other dataset compatibility work

A separate ARISE compatibility audit was performed for Online Boutique and other distributed-system traces. The Online Boutique simple archive was checksummed, and the audit covered 6,720 records grouped into 2,332 run/episode/window groups, of which 2,194 were multi-service groups. Cross-service window boundaries were identical in the checked groups. Window durations ranged from approximately 30.0005 to 624.2045 seconds; observed service counts per group were 2 services in 387 groups, 3 in 1,420 groups, and 4 in 387 groups. This audit is provenance/compatibility work and is not the same input dataset as the 2026 supervised training campaign.

## 4. Data preparation and preprocessing

### 4.1 Raw extraction

`ai/scripts/datasets/prepare_online_boutique_2026_data.py` reads the original ZIP archives directly. It does not need to unpack or modify the source archives. It parses injection metadata, indexes timestamped metric JSON files, selects metric files overlapping each case window, and constructs one `[120, 11, 5]` sequence per case.

Metric timestamps are required to be integer-second samples. The script rejects duplicate values at the same case/node/channel/timestamp, missing required service metric keys, missing expected application metric timestamps, and unexpected Redis values. Raw values are kept in their source units; scaling/normalization is deferred to the training fold pipeline.

### 4.2 Missing values and masks

`observation_mask` is `True` only for finite source telemetry observations. A separate static `feature_mask` identifies structurally supported channels; all five Redis channels are `False`. This separates two concepts:

- **structural absence:** a channel is not provided by the dataset, such as Redis telemetry;
- **case/time missingness:** a normally supported telemetry value is absent at particular timestamps.

The model's preprocessing fills the values needed for numeric computation, but it preserves the original boolean observation mask. Unavailable structural channels are set to zero after normalization while remaining marked unavailable.

### 4.3 Training-only imputation and normalization

The shared `prepare_inner_split` function in `ai/scripts/training/train_gru_gnn.py` starts from `X_raw.npy` for each split. It:

1. fits per-node/per-feature medians using only the current training cases' finite observations;
2. fills missing values within each case's own time sequence by linear interpolation (`numpy.interp`); if a case has no observed value for a supported feature, it uses the training-derived median;
3. sets structurally unavailable features to zero;
4. computes per-node/per-feature means and standard deviations from the filled training portion only;
5. standardizes both training and validation/test data using those training-only statistics; near-zero standard deviations use a scale of 1.0;
6. returns the original observation masks alongside the normalized values.

Inner validation is recomputed from raw data rather than slicing already outer-normalized arrays. This is deliberate: validation repetitions must not contribute to the imputation medians, means, or scales used to evaluate the corresponding inner model.

## 5. Model architecture

### 5.1 Shared model input and temporal encoder

The three model classes use a common input contract: preprocessed floating telemetry `x` and a Boolean `observation_mask`, both shaped `[batch, time, nodes, features]`. For the 2026 data, five telemetry channels are paired with five observation-mask channels, giving `input_channels=10` after concatenation. Missing values must already be imputed and `x` must be finite; the model classes do not fit preprocessing statistics.

The shared temporal path folds nodes into the batch dimension, applies the same one-layer unidirectional GRU to every node sequence, and pools hidden states using learned scalar temporal attention. Dropout follows temporal pooling. A shared node-scoring MLP produces one logit per graph node, after which the five root-cause candidate nodes are selected in canonical label order.

### 5.2 Static directed `GRUGNN`

The exact implementation in `ai/models/gru_gnn.py` is now documented in [the neural model implementation reference](../models/NEURAL_MODEL_IMPLEMENTATION_REFERENCE.md). The adjacency convention is `A[u,v] > 0` when node `u` calls/depends on node `v`. Separate row-normalized incoming (`A.T`) and outgoing (`A`) aggregations are registered as buffers alongside the adjacency and root-cause indices.

Each of the default two graph layers adds three projected contexts (self, incoming neighbours, outgoing neighbours), applies LayerNorm and GELU, then uses dropout in a residual update. The shared classifier is `32 -> 16 -> 1` at default width. It returns five raw logits, not softmax probabilities. The default static graph model has 11,265 trainable parameters.

### 5.3 `MaskedGRUGNN`

`ai/models/gru_gnn_masked.py` subclasses `GRUGNN`, reusing the base temporal encoder, graph layers and classifier without adding trainable parameters. For each sample, a node is available when at least one telemetry channel is observed at any timestep. A directed edge remains active only if both endpoints are available. The model zeros unavailable node embeddings before graph message passing and after every graph layer. It rejects a sample if any of the five candidate root-cause services is entirely unavailable.

The default masked model has the same 11,265 trainable parameters and state-dict layout as `GRUGNN`. `redis-cart` has no observed telemetry in the 2026 dataset, no outgoing edge, and one incoming edge from `cartservice`; this specific topology matters when interpreting the small inference-time effect of toggling the Redis mask, but it is not a general argument against missing-node masking.

### 5.4 `GRUOnly` graph-removal controls

The exact `ai/models/gru_only.py` source was supplied in terminal output and is documented in the neural model reference. It retains the shared GRU, temporal attention/pooling, dropout, and shared node classifier but has no adjacency, graph buffers, graph layers, or inter-node communication. The Boolean observation mask is still concatenated to the telemetry values.

The standard GRU-only model has 4,801 parameters at hidden width 32. The parameter-matched variant uses hidden width 53 and classifier width 16 for 11,269 parameters, four more than the 11,265-parameter graph model (approximately 0.0355%). Equal parameter budgets do not make the architectures functionally identical: the graph-free model allocates additional capacity to temporal encoding rather than directed message passing.

The model classes implement forward computation and validation only. Dataset loading, fold creation, leakage-safe imputation/normalization, optimization, epoch selection, checkpointing and metric calculation belong to the training/evaluation runners.

## 6. 2026 training and evaluation design

### 6.1 Grouped outer folds

The 2026 masked training runner treats repetition ID as the grouping unit.

**Anomaly campaign:** 10 outer folds. Fold `r` holds out repetition `r` for all five services and all six fault types: 30 test cases and 270 training cases. The nine remaining repetitions are split into three inner validation groups (three repetitions per group). For each inner split, the other six repetitions provide 180 training cases and the held-out inner group provides 90 validation cases.

**SLA-failure campaign:** 20 outer folds. Fold `r` holds out repetition `r` across the five services: 5 test cases and 95 training cases. The other 19 repetitions are split into three inner validation groups of 6, 6, and 7 repetitions; inner train/validation counts follow those group sizes. Every case is evaluated once across a complete outer-fold run.

The fold planner checks expected case counts, class balance, unique IDs, absence of train/test overlap, and the split preprocessing contract.

### 6.2 Epoch selection and fitting

Each inner split is trained for the configured maximum number of epochs. The runner records validation cross-entropy at every epoch. It computes a case-count-weighted mean validation loss across the three inner splits for each epoch and selects the epoch with the lowest weighted mean. It then initializes a fresh outer-fold model, trains on all outer-training cases for the selected number of epochs, and evaluates the untouched outer test repetition once.

No outer test fold is used for epoch selection. Run output records the fold plans, inner histories, epoch-selection curves, outer training histories, checkpoints, per-fold metrics, pooled out-of-fold predictions, and run configuration/metadata. Input arrays are read-only.

### 6.3 Default 2026 optimizer/training configuration

| Setting | Default |
|---|---:|
| Hidden channels | 32 |
| Directed graph layers | 2 |
| Dropout | 0.20 |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Batch size | 8 |
| Maximum epochs for inner selection | 80 |
| Gradient-norm clipping | 1.0 |
| Default seed | 20261226 |
| Worker threads | 4 |
| Deterministic algorithms | Requested by default |

The 2026 training settings are separate from the earlier RE2 protocol, whose GRU-GNN protocol used an 80-epoch maximum while the parameter-matched RE2 protocol documented a 160-epoch maximum for that separate experiment.

## 7. Evaluation measures

- **Top-1 accuracy:** proportion of test cases whose highest-scoring candidate is the correct root-cause service.
- **Top-3 accuracy:** proportion where the correct service appears within the three highest-scoring candidates.
- **Macro-F1:** arithmetic mean of per-class F1, giving each of the five root-cause services equal weight.
- **Mean reciprocal rank (MRR):** average reciprocal rank of the true root-cause service.
- **Per-class precision/recall/F1 and confusion matrices:** used to identify class-specific errors and distributional behavior.

The balanced 2026 campaign's majority-class top-1 baseline is 20%.

## 8. Telemetry collection and graph-validation work

The following items are historical project-session records and are not all represented as files in the uploaded documentation bundle. Preserve them as engineering activity notes and verify the referenced configuration/output files from the local repository before the final report.

### 8.1 Online Boutique graph artifact validation

The project generated and checked an Online Boutique v0.10.7 dependency graph in CSV, DOT, JSON, and Markdown forms. The CSV was checked as 16 physical lines (header plus 15 directed edges), with 11 columns, LF-only line endings, and a successful validation exit code. The graph is 11 nodes and 15 directed edges. Architecture/protobuf references and captured spans were used to validate service-call directions.

### 8.2 Kubernetes and OpenTelemetry

The recorded runtime was Minikube with the Online Boutique services deployed in the `default` namespace. Service images were based on version `v0.10.7`; the `loadgenerator` deployment was also rolled out. An OpenTelemetry Collector deployment lived in namespace `monitoring`, using `otel/opentelemetry-collector-contrib:0.166.0` and ConfigMap `opentelemetry-collector-config`.

The recorded baseline collector configuration included an OTLP gRPC receiver on `0.0.0.0:4317`, a batch processor, a Prometheus exporter on `0.0.0.0:8889`, and a `span_metrics` connector with a 15-second flush interval. The live traces pipeline exported only `span_metrics`. An attempt to add the `service_graph` connector was not successfully applied to the live configuration; therefore service-graph metrics should not be claimed as collected from that attempted configuration.

A debug trace capture was produced at `otel-step6-debug-traces-20261222-031310.log`. It showed `productcatalogservice` spans, including gRPC `ProductCatalogService/GetProduct` and `ListProducts` server spans and client-side gRPC spans. This supported the trace-level call-path validation, but the service-graph connector itself remained unverified.

### 8.3 Prometheus resource telemetry extraction

A 30-minute Prometheus extraction was recorded for `2026-12-22T04:05:00Z` through `2026-12-22T04:35:00Z`, at a 30-second grid. Recorded coverage included readiness (36 series / 2,196 samples), endpoints (13 / 793), restarts (12 / 732), and latency (38 / 2,318). CPU/memory/throttling collection was initially incomplete; Prometheus was then started and cAdvisor/kubelet resource series were obtained for application pods. The associated diagnostic record is `ai/docs/telemetry/prometheus-resource-metrics-diagnostic-v2.txt`.

## 9. Reproducibility and provenance controls

The runners record run arguments, Python/NumPy/PyTorch versions, device, seed, and Git revision where available. The masked runner hashes input arrays/manifests and relevant model/runner files. It stores checkpoint model configuration, graph adjacency, node/channel/class ordering, feature masks, outer normalization, and the declared offline diagnosis window.

The multi-seed summarizer independently validates that every run is complete, contains the expected cases/folds, and uses the same out-of-fold case IDs across models and seeds. The paired comparison validates that predictions, labels, and fold IDs match across all models before performing paired analysis.

Exact bitwise reproducibility across CPU/GPU hardware and different PyTorch/CUDA versions is not guaranteed. The observed multi-seed hardware/software mix is documented in the model evaluation report.

## 10. Scope and limitations

1. The 2026 dataset represents one microservice benchmark and five root-cause services. It does not establish transfer to unseen applications or root-cause classes.
2. Diagnosis windows include post-injection data; this is offline/window-based diagnosis, not pre-injection prediction.
3. Fifty anomaly cases were reported as silent, but their IDs were not published. All 300 anomaly cases were retained; results describe the released, unfiltered campaign.
4. Redis has no observed telemetry in the 2026 data. MaskedGRUGNN prevents the unavailable node from contributing embeddings/messages, but root-cause candidate nodes must have at least one observation.
5. The missing-node comparison is inference-time only; no separately trained standard GRUGNN was completed.
6. The paired fold-bootstrap intervals and sign-flip tests are exploratory because outer-fold training sets overlap. The four-seed mean/SD results are descriptive, not formal inferential tests.
7. Mixed CPU and CUDA execution across the four-seed campaign weakens strict environment matching across seeds; report actual per-run device metadata.
8. Selected-metric screening is not a ground-truth definition of silence. The 44 candidate cases cannot be equated to the source's 50 author-reported silent injections.
9. The first documentation source archive omitted the base `GRUGNN` and `GRUOnly` model files. Their exact terminal contents were subsequently supplied and used to complete the module-level architecture record. The prepared graph files, full arrays, failure manifest, source archive checksums, and run-level metadata still need to be captured from the authoritative local working tree for the eventual full-project appendix.

## 11. Related documents and artifact locations

- [Implementation and experiment log](AI_IMPLEMENTATION_LOG.md)
- [Neural model implementation reference](../models/NEURAL_MODEL_IMPLEMENTATION_REFERENCE.md)
- [2026 model evaluation](../experiments/ONLINE_BOUTIQUE_2026_MODEL_EVALUATION.md)
- [Silent-injection investigation](../datasets/online-boutique-2026/SILENT_INJECTION_INVESTIGATION.md)
- Training protocols: `ai/docs/training/`
- RCAEval dataset notes: `ai/docs/datasets/rcaeval/README.md`
- Prometheus diagnostic: `ai/docs/telemetry/prometheus-resource-metrics-diagnostic-v2.txt`
