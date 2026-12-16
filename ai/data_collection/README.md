# VR-PIE Data Collection and Preparation

## Purpose

This directory contains the telemetry collection, experimental
configuration, historical enrichment, and dataset preparation pipeline
for the Verified Recovery Predictive Intelligence Engine (VR-PIE).

The current work investigates prediction of sustained CartService
performance degradation using infrastructure and application telemetry.

## Pipeline

1. `collect_prometheus.py` collects timestamped Kubernetes and
   container telemetry.
2. `backfill_cpu_throttling.py` enriches older observations with
   historical CPU throttling measurements.
3. `backfill_application_latency.py` adds CartService AddItem and
   GetCart p95 latency measurements from OpenTelemetry span metrics.
4. `prepare_service_failure_dataset_v5.py` generates event-audited
   windows with separate availability and performance targets.
5. `create_infrastructure_only_dataset.py` derives six-feature
   model inputs from the eight-feature application datasets.

Raw observations are kept separate from enriched and processed outputs.

## Window configuration

- Sampling interval: 30 seconds.
- Input history: 5 minutes.
- Input observations: 11.
- Prediction horizon: 60 seconds.
- Future observations used for performance labeling: 2.

## Input variants

### Infrastructure-only: 6 features

- `ready_pod_count`
- `ready_endpoint_count`
- `container_restarts_last_5m`
- `cpu_cores`
- `memory_bytes`
- `cpu_throttling_percentage`

### Combined: 8 features

The six infrastructure features plus:

- `cartservice_additem_p95_ms`
- `cartservice_getcart_p95_ms`

Application latency is also used to construct the performance target.
When evaluating the infrastructure-only variant, latency must not be
included in model input tensors.

## Prediction targets

### Availability

The existing availability target uses Kubernetes Ready pod and
ready EndpointSlice evidence:

- `AVAILABLE`
- `UNAVAILABLE`
- `AMBIGUOUS`

This target does not represent end-to-end application success.

### Performance degradation

The separate performance target is:

- `DEGRADED`
- `NOT_DEGRADED`
- `AMBIGUOUS`

A future target is `DEGRADED` when either CartService operation exceeds
its threshold at both observations inside the future 60-second horizon.

An intervention inside the prediction horizon produces an
`AMBIGUOUS` target.

### Provisional latency thresholds

Thresholds were calibrated as twice the nearest-rank 90th percentile
of one 61-observation healthy baseline:

| Operation | Threshold |
|---|---:|
| AddItem p95 | 7.467 ms |
| GetCart p95 | 5.625 ms |

These thresholds are experimental and require validation against
additional independent healthy baselines.

## Current experimental snapshot

Seven experiments have been processed:

- One healthy baseline.
- One 20% CPU stress experiment.
- One 25% CPU stress experiment.
- Two 30% CPU stress experiments.
- Two 35% CPU stress experiments.

Each dataset variant contains 151 windows.

Performance labels across the current snapshot:

| Label | Windows |
|---|---:|
| NOT_DEGRADED | 113 |
| DEGRADED | 14 |
| AMBIGUOUS | 24 |

Three positive windows have no application-latency threshold breach
anywhere in the input window. These occurred while CPU stress was
already active; they are not examples of predicting fault injection
before it occurs.

## Important limitations

- The windows overlap and are not statistically independent.
- Experiments from the same run must remain in the same data split.
- There is only one long healthy baseline experiment.
- The current positive examples are few and come from controlled CPU
  stress experiments.
- The performance thresholds are provisional.
- The current experiments do not establish generalization to
  spontaneous failures or other services.
- The 60-second target represents future sustained performance
  degradation, not exact failure onset.

The current datasets are research-stage artifacts. Model training
and performance claims must wait for additional experimental
diversity and validation.

## Reproducibility

The final v5 application and infrastructure-only dataset variants
are stored separately:

- `processed_v5_application/`
- `processed_v5_infrastructure_only/`

Raw experiment CSVs, metadata, event logs, and relevant Chaos Mesh
configuration snapshots are retained under `raw/`.

Intermediate v1-v4 and other historical processing outputs are not
part of the curated v5 dataset snapshot.
