# Phase 1 — Normal-Operation Baseline

**Project:** Verified Recovery
**Environment:** Online Boutique v0.10.7 on Kubernetes (Minikube)
**Measurement date:** 5 December 2026 (UTC)
**Observation window:** Approximately 14 hours
**Purpose:** Record the system's observed behavior under its normal synthetic workload so that later failure-injection experiments can be compared against it.

## 1. Workload Configuration

The Online Boutique application's built-in Locust load generator was used. No separate load-testing tool was required.

| Setting | Value |
|---|---:|
| Simulated users | 10 |
| User spawn rate | 1 user/second |
| Frontend target | `frontend:80` |
| Workload behavior | Browse products, change currency, add/view cart, and attempt checkout |

**Important:** The configured rate of `1` is the rate at which Locust spawns users. It does not mean the workload sends exactly one HTTP request per second.

## 2. Kubernetes Health During the Observation Window

- All 12 Online Boutique application pods were in the `Running` state when checked.
- No new application-pod restarts were observed during the selected 14-hour window.
- The load-generator process remained running during the observation window.
- The OpenTelemetry Collector was running, and its Prometheus scrape target was `UP`.

Historical restart counts existed before the observation window; this baseline records the behavior during the selected window, not the entire lifetime of the pods.

## 3. CPU Baseline

The following values are the 14-hour time averages of the Prometheus CPU recording rule, expressed in CPU cores. They are averages, not peak CPU usage.

| Pod | Average CPU |
|---|---:|
| adservice | 0.00180 cores (1.80 mCPU) |
| cartservice | 0.00532 cores (5.32 mCPU) |
| checkoutservice | 0.00132 cores (1.32 mCPU) |
| currencyservice | 0.01336 cores (13.36 mCPU) |
| emailservice | 0.00486 cores (4.86 mCPU) |
| frontend | 0.01790 cores (17.90 mCPU) |
| loadgenerator | 0.00707 cores (7.07 mCPU) |
| paymentservice | 0.00137 cores (1.37 mCPU) |
| productcatalogservice | 0.00859 cores (8.59 mCPU) |
| recommendationservice | 0.01569 cores (15.69 mCPU) |
| redis-cart | 0.00393 cores (3.93 mCPU) |
| shippingservice | 0.00113 cores (1.13 mCPU) |
| **Total across the 12 reported pods** | **approximately 0.0823 cores (82.3 mCPU)** |

PromQL used:

```promql
avg_over_time(
  node_namespace_pod_container:container_cpu_usage_seconds_total:sum_rate5m{
    namespace="default"
  }[14h]
)
```

## 4. Memory Baseline

The following values are the 14-hour averages of `container_memory_working_set_bytes` for the reported namespace/pod series. Values are converted to MiB (1 MiB = 1,048,576 bytes).

| Pod | Average working-set memory |
|---|---:|
| adservice | 113.4 MiB |
| cartservice | 74.4 MiB |
| checkoutservice | 13.0 MiB |
| currencyservice | 53.3 MiB |
| emailservice | 36.2 MiB |
| frontend | 22.3 MiB |
| loadgenerator | 70.2 MiB |
| paymentservice | 54.8 MiB |
| productcatalogservice | 18.3 MiB |
| recommendationservice | 33.7 MiB |
| redis-cart | 16.2 MiB |
| shippingservice | 20.9 MiB |
| **Total across the 12 reported pods** | **approximately 526.7 MiB** |

PromQL used:

```promql
avg_over_time(
  container_memory_working_set_bytes{
    job="kubelet",
    metrics_path="/metrics/cadvisor",
    namespace="default"
  }[14h]
)
```

## 5. Server-Span Latency Baseline (P95)

P95 latency was calculated from OpenTelemetry span-duration histograms for server-side spans. The gRPC health-check span was excluded. Values are in milliseconds.

| Service | Span | P95 latency |
|---|---|---:|
| frontend | GET | 49.66 ms |
| frontend | POST | 43.36 ms |
| checkoutservice | PlaceOrder | 48.75 ms |

PromQL used:

```promql
histogram_quantile(
  0.95,
  sum by (le, service_name, span_name) (
    rate(
      traces_span_metrics_duration_milliseconds_bucket{
        service_name=~"frontend|checkoutservice",
        span_kind="SPAN_KIND_SERVER",
        span_name!~"grpc.health.v1.Health/Check"
      }[14h]
    )
  )
)
```

Approximate span counts over the same window:

| Service | Span | Observations |
|---|---|---:|
| checkoutservice | PlaceOrder | 4,723 |
| frontend | GET | 115,665 |
| frontend | POST | 28,785 |
| **Total** | | **approximately 149,173** |

PromQL used for counts:

```promql
sum by (service_name, span_name) (
  increase(
    traces_span_metrics_duration_milliseconds_count{
      service_name=~"frontend|checkoutservice",
      span_kind="SPAN_KIND_SERVER",
      span_name!~"grpc.health.v1.Health/Check"
    }[14h]
  )
)
```

## 6. Recorded Server-Span Error Rates

These percentages represent the proportion of relevant server spans that OpenTelemetry recorded with `STATUS_CODE_ERROR` during the observation window.

| Service | Span | Recorded span error rate |
|---|---|---:|
| checkoutservice | PlaceOrder | 0.4235% |
| frontend | POST | 0.0695% |
| frontend | GET | 0% |

**Interpretation:** These are OpenTelemetry span-status error rates. They must not be presented as the overall HTTP failure rate or as a complete measure of every application-level failure. Instrumentation does not necessarily mark every unsuccessful business operation or HTTP response as an error span.

## 7. Client-Span Dependency Observations

The 14-hour client-span measurements also showed:

| Calling service | Dependency / operation | Recorded client-span error rate |
|---|---|---:|
| checkoutservice | PaymentService | 0.4663% |
| frontend | checkoutservice `PlaceOrder` | 0.4663% |
| checkoutservice | EmailService | 0% |
| Other monitored dependencies | | 0% |

The matching PaymentService and frontend-to-checkoutservice percentages are consistent with payment errors propagating through checkout, but the percentages alone do not prove that each error is the same request. Trace-level correlation would be needed to establish that.

## 8. Known Workload Limitation

During the same approximate 14-hour period, the current PaymentService pod logs contained **21** `UnacceptedCreditCard` rejections. The logged reason was that the generated card was classified as `visa_electron`, which the sample PaymentService implementation does not accept; it accepts Visa or MasterCard.

These are synthetic test-data validation failures, not evidence by themselves of infrastructure instability. They should remain documented when interpreting checkout errors. The count comes from the PaymentService log query using `--since=14h` and `grep -c 'UnacceptedCreditCard'`.

The OpenTelemetry span error measurements and the load generator's HTTP failure statistics measure different things. Do not treat them as interchangeable. Any future report of an overall HTTP failure rate should be based on Locust's corresponding run statistics or an explicitly defined HTTP request metric over the same time window.

## 9. Use of This Baseline

This document records the normal-operation reference values before controlled fault injection. During the cartservice PodChaos experiment, collect the same CPU, memory, P95 latency, and error measurements, along with pod recovery evidence. Compare the failure-period and post-recovery measurements with this baseline, keeping the workload configuration and measurement windows as consistent as possible.

These values describe the specific Minikube environment and workload observed on 5 December 2026. They are not universal performance targets or capacity limits.

## 10. References

- [Online Boutique v0.10.7 load-generator task definitions](https://github.com/GoogleCloudPlatform/microservices-demo/blob/v0.10.7/src/loadgenerator/locustfile.py)
- [Online Boutique v0.10.7 PaymentService card validation](https://github.com/GoogleCloudPlatform/microservices-demo/blob/v0.10.7/src/paymentservice/charge.js)
