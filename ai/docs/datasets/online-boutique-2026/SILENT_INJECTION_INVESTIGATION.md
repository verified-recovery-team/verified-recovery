# Online Boutique 2026 — silent-injection investigation

**Purpose:** investigate the source README's statement that 50 of 300 anomaly injections produced no observable change, without guessing case IDs or modifying the dataset.\
**Source archive:** `ai/data/external_compatibility_audit/online-boutique-2026-zenodo-22942816/ob_online_boutique.zip`\
**Prepared manifest:** `ai/data/processed/online_boutique_2026/20261225T230336Z/anomaly_case_manifest.csv`

## 1. Ground truth limitation

The 2026 source README states that 50/300 anomaly injections produced no observable change and says they occurred mostly on `emailservice` (a mock gRPC stub) and `recommendationservice` (a pure in-memory process). It does not list the 50 case IDs or define a case-level silence label.

All 300 anomaly manifest rows have `signal_status=not_individually_assessed`. None was automatically excluded. The objective of this investigation was to generate evidence about potential low-observability cases, not to manufacture author-confirmed labels.

## 2. Metric/event screening method

The script is `ai/scripts/datasets/audit_online_boutique_silent_cases.py`. It indexes metric JSON files and Kubernetes event CSV files by their embedded time intervals, then evaluates each of the 300 anomaly cases over three phases:

- **Baseline:** 300 seconds immediately before injection;
- **Injection:** the full injection interval;
- **Recovery:** 300 seconds immediately after injection.

For each available target-service metric and selected frontend metric, it records sample count, median, mean, p95, minimum, maximum, percentage median change, baseline-MAD robust z-score, and a boolean screen flag.

The target metrics are selected by fault type. Examples include CPU for CPU injection, memory for memory injection, disk I/O for disk injection, latency p50/p90 for delay, error/latency/workload for packet loss, and socket for socket injection. Selected frontend latency/error/workload metrics are considered as impact indicators.

The exploratory shift threshold is:

- absolute median percentage change ≥20%; or
- absolute robust z-score ≥3, where the baseline scale is `1.4826 × MAD`; or
- a new nonzero error p95 when baseline error p95 is zero.

A case is marked `no_large_shift_detected_by_screen` only when neither target-relevant nor selected frontend-relevant metrics are flagged and the expected relevant feature coverage is sufficient. This is a heuristic screening rule, not an author-provided definition of silence and not proof of causation.

## 3. Corrected metric-name parser

The first run (`20261228T003550Z`) produced 248 `possible_observable_metric_shift` and 52 `inconclusive_metric_coverage` cases, with no no-shift candidates. The audit code contained a parsing defect:

```python
base_name = key.rsplit("_", 1)[-1]
```

This converted `latency_50` to `50` and `latency_90` to `90`, so latency features were not recognized as their full relevant names. The code was corrected to strip the full known prefix:

```python
base_name = (
    key[len("frontend_"):] if key.startswith("frontend_")
    else key[len(service) + 1:]
)
```

The pre-correction script was compared with the corrected version before finalizing this audit. Its only source difference was the `base_name` extraction: the old `key.rsplit("_", 1)[-1]` retained only the text after the final underscore, while the corrected code strips the full service prefix. The temporary backup was removed after this comparison. The corrected output `20261228T004728Z` is the authoritative metric screen.

## 4. Corrected screening results

The corrected audit processed 300 cases and produced 3,600 metric-feature rows and 4,489 matching Kubernetes event rows.

| Screening result | Cases |
|---|---:|
| Possible observable metric shift | 256 |
| No large shift detected by the screen | 44 |
| Inconclusive coverage | 0 |
| **Total** | **300** |

The 44 candidates are distributed as follows:

| Service | Disk | Loss | Memory | Total |
|---|---:|---:|---:|---:|
| `checkoutservice` | 2 | 2 | 0 | 4 |
| `currencyservice` | 8 | 4 | 0 | 12 |
| `emailservice` | 5 | 2 | 1 | 8 |
| `productcatalogservice` | 6 | 4 | 0 | 10 |
| `recommendationservice` | 7 | 3 | 0 | 10 |
| **Total** | **28** | **15** | **1** | **44** |

The 44 are not the author's 50 known silent IDs. The distribution also does not reproduce the README's “mostly emailservice and recommendationservice” claim: only 18 of the 44 screen candidates are in those two services. This difference does not disprove the source statement because the local screen uses selected metrics and thresholds rather than the authors' unpublished per-case assessment.

## 5. Trace/log activity audit

The 44 candidates were checked against timestamp-indexed traces and logs in the original archive. The script indexed 2,321 trace CSV files and 2,321 log CSV files and compared the same three phases. Output directory:

`ai/data/processed/online_boutique_2026/silent_case_trace_log_audit/20261228T005153Z/`

Files:

- `phase_summary.csv`: 132 rows (44 cases × 3 phases);
- `service_activity.csv`: 1,452 rows (44 × 3 × 11 services);
- `target_trace_operations.csv`: target-service operation counts.

All 44 candidates had nonzero target-service span activity in baseline, injection, and recovery. Counts were therefore normalized by phase duration before comparing activity. The median target span-rate injection/baseline ratios were:

| Service / fault | n | Median injection / baseline trace-rate ratio |
|---|---:|---:|
| Checkout / disk | 2 | 0.934 |
| Checkout / loss | 2 | 0.938 |
| Currency / disk | 8 | 0.980 |
| Currency / loss | 4 | 0.976 |
| Email / disk | 5 | 0.977 |
| Email / loss | 2 | 1.086 |
| Email / memory | 1 | 1.007 |
| Product Catalog / disk | 6 | 1.035 |
| Product Catalog / loss | 4 | 1.004 |
| Recommendation / disk | 7 | 1.035 |
| Recommendation / loss | 3 | 1.038 |

These are descriptive count-rate ratios from small groups, not tests of causality. The target span volumes generally stayed in the same range; no candidate had a complete absence of target-service spans.

### 5.1 Logs coverage

The service activity audit found no `productcatalogservice` value in `container_name` for the selected log files. In the additional check covering 48 log files overlapping Product Catalog candidate windows, the observed container names included `frontend`, `currencyservice`, `cartservice`, `recommendationservice`, `adservice`, `checkoutservice`, `shippingservice`, `paymentservice`, and `emailservice`, but no `productcatalogservice`.

This is a **log-coverage/mapping gap**. It is not evidence that Product Catalog had no execution or no trace activity; the service had substantial trace spans in the same windows. Keyword-based error matching also found no useful target-service error signal in these candidate logs.

## 6. Trace status and error interpretation

The status audit originally counted all non-200 responses, but that grouped HTTP 302 redirects together with server errors. The follow-up separated the status classes.

Across the 44 candidates, frontend spans aggregated by phase were:

| Phase | Total frontend spans | HTTP 200 | HTTP 302 | HTTP 500 |
|---|---:|---:|---:|---:|
| Baseline | 372,311 | 368,742 | 3,562 | 7 |
| Injection | 712,585 | 705,753 | 6,830 | 2 |
| Recovery | 366,569 | 362,918 | 3,595 | 56 |

All recorded target-service spans in these candidate windows had HTTP 200 and no non-empty response flags. The frontend's HTTP 302 responses are redirects and should not be described as failures. The 5xx and response-flag activity is concentrated in a few recovery windows; it must be attributed per case and checked against other chaos events before drawing conclusions.

## 7. Seven overlapping independent chaos experiments

The event audit was corrected to distinguish actual `NetworkChaos`/`StressChaos` experiment objects from their `PodNetworkChaos` companion records. The same-object mismatch check returned zero. Exactly seven candidates had a different chaos experiment recorded in at least one of their baseline, injection, or recovery windows.

Lifecycle starts and stops were reconstructed to measure exact overlap with the candidate's 300-second baseline/recovery window or full injection interval:

| Candidate | Different experiment | Phase | Overlap | Fraction of 300s phase |
|---|---|---|---:|---:|
| `currencyservice_disk_8` | Recommendation packet loss | Recovery | 289 s | 96.3% |
| `currencyservice_disk_9` | Recommendation delay | Recovery | 274 s | 91.3% |
| `emailservice_disk_5` | Recommendation memory stress | Baseline | 229 s | 76.3% |
| `productcatalogservice_disk_5` | Product Catalog socket fault | Recovery | 164 s | 54.7% |
| `productcatalogservice_loss_7` | Currency memory stress | Recovery | 119 s | 39.7% |
| `recommendationservice_disk_8` | Checkout socket fault | Recovery | 279 s | 93.0% |
| `recommendationservice_loss_4` | Currency disk stress | Baseline | 288 s | 96.0% |

Therefore:

- 2 candidate baseline windows were contaminated by another recorded chaos experiment;
- 5 candidate recovery windows were contaminated;
- 37 candidates had no other chaos experiment recorded in their three observation windows.

“Clean” means no different Chaos experiment object was found in the archived Kubernetes events for the selected windows. It does not exclude unrecorded faults, load changes, missing events, or other external interference.

## 8. Case-level investigation: `productcatalogservice_disk_5`

This case illustrates why the recovery phase cannot be attributed to the disk injection alone.

### 8.1 Event timeline

| UTC time | Observation |
|---|---|
| 01:21:11 | Product Catalog disk StressChaos started |
| 01:30:08 | Product Catalog disk experiment deleted/recovery initiated |
| 01:32:25 | A separate Product Catalog socket NetworkChaos started and was applied |
| 01:32:30.036 / 01:32:30.404 | Two frontend-to-Recommendation traces contain upstream flags |
| 01:32:43 | Recommendation container failed its liveness probe; Kubernetes scheduled restart |
| 01:32:48 | Recommendation container started again; readiness probe returned HTTP 500 |
| 01:32:48 onward | Frontend logs reported failed recommendation requests |
| 01:32:51–01:32:53 | Recommendation readiness/liveness probes timed out |
| 01:38:11 | Product Catalog socket NetworkChaos deleted/recovered |

The socket fault overlaps 164 seconds of the disk case's 300-second recovery window.

### 8.2 Trace correlation

During the Product Catalog disk case's recovery window, the full error/flag extraction recorded 109 affected spans: 97 frontend and 12 Recommendation-service spans. No Product Catalog spans appeared among those affected spans. Two traces contain both frontend and Recommendation spans; in both, the Recommendation span's parent ID matches the frontend span ID. The frontend span carried `UH` and the Recommendation span carried `UC`, although both status codes were reported as HTTP 200 in the trace records.

The remaining affected spans did not provide a complete frontend–Recommendation relationship in the extracted dataset. They must not be presented as a fully observed call chain.

### 8.3 Logs and Kubernetes health evidence

Within `2026-03-16T01:30:00Z`–`01:35:00Z`, the archived logs contained 1,133 frontend entries and 284 Recommendation-service entries. Ten frontend messages matched the error/retry keyword search, including:

- `failed to get product recommendations`
- `request error`

The Kubernetes events report the Recommendation pod failed its liveness probe and was restarted; readiness probes then failed with HTTP 500 or timed out.

This evidence establishes a concurrent Product Catalog socket chaos experiment and a Recommendation service health/restart incident during the disk case's recovery period. It does **not** prove which event caused the Recommendation failure. The disk-only recovery result is confounded and must not be used as clean evidence of disk-fault behavior.

## 9. Case-level investigation: `recommendationservice_disk_8`

The frontend trace extraction showed one HTTP 500 in baseline and eight HTTP 500 spans during recovery, with no response flags in those spans. The sampled baseline failure was a frontend `/cart/checkout` span. The recovery error samples also referenced `/cart/checkout`; the sampled trace records did not expose a correlated Recommendation-service span.

A separate Checkout socket NetworkChaos experiment overlapped 279 seconds of the 300-second recovery window (93.0%). The recovery errors therefore cannot be attributed to the Recommendation disk injection. This is another confounded recovery window.

## 10. Clean-case latency comparison

After removing the seven cases with recorded overlapping Chaos experiments from the candidate analysis (not from the dataset), 37 candidates remained for descriptive trace-duration comparison:

| Fault | Clean cases | Median target-service p95 duration change, injection vs baseline |
|---|---:|---:|
| Disk | 23 | +0.68% |
| Loss | 13 | +0.06% |
| Memory | 1 | +6.43% |

These p95 values came from the trace CSV `duration` field. Its unit was not independently verified in this audit, so only the relative percentage change is reported. The groups are descriptive and small; no formal significance test was run. The values support “little selected target-trace latency change in these 37 candidate cases,” not an author-confirmed silent label.

One caveat: `emailservice_mem_4` had readiness and liveness probe failures during its own memory injection. This is a potentially observable operational effect despite its no-large-shift selected-metric screen result. It should remain a candidate requiring careful interpretation, not be called silent based solely on the metric screen.

### 9.1 Diagnostic implementation notes

Two early diagnostic outputs were not used as final evidence:

- The first trace/log rate CSV did not populate its `target_trace_ids` helper field because the exploratory script did not initialize the per-service set. The span counts and rate calculations were populated; the zero-valued unique-trace helper must be ignored.
- A preliminary frontend “non-200” rate table counted HTTP 302 redirects together with HTTP errors. The follow-up extraction separated 302 redirects, 5xx responses, and Envoy response flags. Only the separated status/flag extraction is used for the interpretation above.

These issues affected diagnostic helper fields/classification, not the prepared dataset, the source trace archive, or model-training outputs.

## 11. Final findings

1. The corrected selected-metric screen identified 44 of 300 anomaly cases with no large shift under the exploratory thresholds.
2. Seven of the 44 have a different Chaos experiment overlapping a baseline or recovery period; 37 have no other Chaos object recorded in their three windows.
3. The 37 clean-window candidates have broadly stable target trace-rate ratios. Their median target-service p95 duration change was +0.68% for disk, +0.06% for loss, and +6.43% for the one memory case.
4. Target-service spans in the 44 candidate windows were HTTP 200 with no recorded target response flags. Frontend 302 redirects are normal redirects, not server failures.
5. Product Catalog logs were not represented by a `productcatalogservice` container name in the selected log files; this is a telemetry coverage gap.
6. Some recovery HTTP 500/Envoy-flag signals coincided with other chaos experiments and pod health failures, so they are confounded rather than evidence against or for the target injection's observability.
7. The local audit does not identify the source README's 50 individual silent case IDs. The 44 candidates are not equal to the author-reported 50.
8. No data cases were deleted, relabelled as author-confirmed silent, or excluded from training as a result of this investigation.

## 12. Output inventory

- Initial screen (superseded): `silent_case_audit/20261228T003550Z/`
- Corrected screen: `silent_case_audit/20261228T004728Z/`
- Distinct chaos-object audit: `silent_case_audit/overlapping_chaos_audit_20261228T010125Z.csv`
- Lifecycle overlaps: `silent_case_audit/chaos_lifecycle_overlap_20261228.csv`
- Trace/log activity: `silent_case_trace_log_audit/20261228T005153Z/`
- Rate comparison: `silent_case_trace_log_rate_audit/case_activity_rates.csv`
- Trace status comparison: `silent_case_trace_log_rate_audit/case_trace_outcomes_20261228T005704Z.csv`
- Preliminary frontend non-200-rate diagnostic (superseded because it counted HTTP 302 redirects together with errors): `silent_case_trace_log_rate_audit/status_check/frontend_non200_rates.csv`
- Final per-case status/flag/duration extraction with 302 separated from 5xx: `silent_case_trace_log_rate_audit/case_trace_outcomes_20261228T005704Z.csv`
- Correlated recovery traces: `trace_correlation_investigation/20261228T005909Z/all_correlated_error_trace_spans.csv`
- Recovery logs/events: `trace_correlation_investigation/followup_20261228T010032Z/`

## Appendix A. Exact 44 candidate case IDs

The following are the exact case files returned by the corrected `20261228T004728Z` screen. An asterisk marks a case with a distinct chaos experiment overlapping one of the baseline/injection/recovery windows. The asterisk is an audit flag, not a case exclusion or relabel.

### Checkout

- `injection_checkoutservice_disk_4.txt`
- `injection_checkoutservice_disk_7.txt`
- `injection_checkoutservice_loss_1.txt`
- `injection_checkoutservice_loss_2.txt`

### Currency

- `injection_currencyservice_disk_10.txt`
- `injection_currencyservice_disk_2.txt`
- `injection_currencyservice_disk_4.txt`
- `injection_currencyservice_disk_5.txt`
- `injection_currencyservice_disk_6.txt`
- `injection_currencyservice_disk_7.txt`
- `injection_currencyservice_disk_8.txt` *
- `injection_currencyservice_disk_9.txt` *
- `injection_currencyservice_loss_2.txt`
- `injection_currencyservice_loss_3.txt`
- `injection_currencyservice_loss_7.txt`
- `injection_currencyservice_loss_8.txt`

### Email

- `injection_emailservice_disk_1.txt`
- `injection_emailservice_disk_3.txt`
- `injection_emailservice_disk_5.txt` *
- `injection_emailservice_disk_6.txt`
- `injection_emailservice_disk_8.txt`
- `injection_emailservice_loss_10.txt`
- `injection_emailservice_loss_8.txt`
- `injection_emailservice_mem_4.txt`

### Product Catalog

- `injection_productcatalogservice_disk_2.txt`
- `injection_productcatalogservice_disk_3.txt`
- `injection_productcatalogservice_disk_4.txt`
- `injection_productcatalogservice_disk_5.txt` *
- `injection_productcatalogservice_disk_6.txt`
- `injection_productcatalogservice_disk_7.txt`
- `injection_productcatalogservice_loss_5.txt`
- `injection_productcatalogservice_loss_7.txt` *
- `injection_productcatalogservice_loss_8.txt`
- `injection_productcatalogservice_loss_9.txt`

### Recommendation

- `injection_recommendationservice_disk_1.txt`
- `injection_recommendationservice_disk_2.txt`
- `injection_recommendationservice_disk_3.txt`
- `injection_recommendationservice_disk_4.txt`
- `injection_recommendationservice_disk_5.txt`
- `injection_recommendationservice_disk_8.txt` *
- `injection_recommendationservice_disk_9.txt`
- `injection_recommendationservice_loss_1.txt`
- `injection_recommendationservice_loss_4.txt` *
- `injection_recommendationservice_loss_8.txt`

## Appendix B. Additional trace-outcome details

The case-level trace-outcome extraction across all 44 candidates recorded the following frontend totals by phase:

| Phase | Frontend spans | HTTP 5xx | HTTP 302 redirects | Non-empty response flags |
|---|---:|---:|---:|---:|
| Baseline | 372,311 | 7 | 3,562 | 0 |
| Injection | 712,585 | 2 | 6,830 | 0 |
| Recovery | 366,569 | 56 | 3,595 | 52 |

The 302 responses are redirects, not server failures. The 52 recovery response flags were concentrated in two cases: 51 in `productcatalogservice_disk_5` and one in `productcatalogservice_loss_7`. The 5xx responses were also concentrated in recovery: 46 in `productcatalogservice_disk_5`, eight in `recommendationservice_disk_8`, with the remainder distributed as isolated events in other candidates. The per-case outcome CSV is the more detailed source for those counts.

For `productcatalogservice_disk_5`, the expanded recovery trace extraction found 109 spans selected by HTTP 5xx or non-empty response flags, across 107 trace IDs: 97 frontend spans and 12 Recommendation-service spans. There were two trace IDs with both a frontend span and Recommendation child span; the child `parentSpanID` matched the frontend `spanID`. No Product Catalog span appeared in that extracted flagged-span set. Both linked traces occurred at 01:32:30 UTC, after a separate Product Catalog socket experiment had started at 01:32:25 UTC. This is evidence of an upstream Recommendation problem during a confounded recovery window, not proof that the preceding Product Catalog disk injection caused it.

The 01:30–01:35 UTC log/event check recorded ten frontend messages such as `failed to get product recommendations` and `request error`. Kubernetes events show the Recommendation pod failed its liveness probe at 01:32:43, restarted at 01:32:48, and then failed readiness/liveness probes. The separate socket experiment began 18 seconds before the liveness failure and overlapped 164 seconds of the candidate's 300-second recovery phase.

For `recommendationservice_disk_8`, the recovery HTTP 500s were frontend `/cart/checkout` spans. A separate Checkout socket experiment overlapped 279 seconds of that case's recovery window. These recovery errors cannot be attributed to the Recommendation disk injection.
