# Verified Recovery — Technical Documentation

**Document scope:** Implemented work and verified experiments through Phase 1
**Project:** Verified Recovery — A deterministic, policy-guided resilience orchestrator for distributed applications

---

## 1. Overview

Verified Recovery is a project intended to improve the resilience and recoverability of distributed applications. It is designed to operate as an external management layer around a Kubernetes-managed application.

A distributed application consists of services that communicate to provide an overall function. A failure or degradation in one service can affect dependent services and user-facing operations. Kubernetes provides workload-management mechanisms such as restarting containers and maintaining the desired number of replicas. These mechanisms do not, by themselves, provide a complete application-level process for diagnosing an incident, selecting a controlled recovery action, checking the result, and recording the outcome.

The intended recovery workflow is:

**Detection → Diagnosis → Policy Decision → Recovery Action → Verification → Fallback**

The Phase 1 implementation establishes the experimental environment and several operational foundations for this workflow:

- A 12-service reference application deployed on Kubernetes.
- Infrastructure metrics collected by Prometheus and displayed in Grafana.
- Distributed tracing from selected application services through an OpenTelemetry Collector.
- Controlled pod-failure injection using Chaos Mesh.
- A normal-operation workload and performance baseline.
- A FastAPI orchestrator with Kubernetes and Prometheus integrations.
- Persistent incident-record storage using SQLite.

The complete automated recovery workflow is not part of the current implementation. The orchestrator's operational endpoints are explicitly invoked; they do not yet automatically detect incidents or independently select recovery actions.

## 2. Phase 1 Scope and Implemented Capabilities

Phase 1 focused on preparing a reproducible distributed application environment, adding observability, testing a controlled failure, collecting normal-operation measurements, and implementing the orchestrator's initial operational interfaces.

| Area | Implemented capability | Evidence or configuration |
|---|---|---|
| Reference application | Online Boutique v0.10.7 deployed; 12 application pods verified running; shopping flow tested | `deploy/online-boutique.yaml`, `docs/img/pods-running.png`, `docs/img/shop-home.png` |
| Kubernetes environment | Single-node Minikube cluster using Docker driver | Environment configuration in Section 4 |
| Metrics monitoring | Prometheus collection and Grafana dashboards for resource metrics | `telemetry/values.yaml`, `telemetry/custom-rules.yaml` |
| Distributed tracing | Seven application services configured to export OTLP traces to the Collector | `deploy/tracing-patches.yaml` |
| Trace-derived metrics | Collector converts spans into metrics and exposes them for Prometheus scraping | `telemetry/opentelemetry/` |
| Fault injection | Chaos Mesh PodChaos experiment kills one `cartservice` pod; Kubernetes creates a replacement | `telemetry/chaos/`, `telemetry/chaos-mesh-values.yaml`, Grafana screenshot |
| Workload and baseline | Built-in Online Boutique load generator used for a 14-hour observation window | `docs/baseline.md` |
| Orchestrator API | Health, pod inspection, CPU metrics, deployment restart, deployment scaling, and incident endpoints | `orchestrator/app/` |
| Incident persistence | SQLite-backed incident records | `orchestrator/app/integrations/incident_store.py` |

## 3. System Architecture

### 3.1 Components

**Reference application — Online Boutique**
Google's Online Boutique is deployed in the `default` namespace. It consists of 12 microservices that implement an e-commerce workflow, including product browsing, cart operations, and checkout. It is used as the distributed workload for monitoring and fault-injection experiments.

**Kubernetes — Minikube**
A local Kubernetes cluster hosts the application, monitoring components, OpenTelemetry Collector, and Chaos Mesh. Kubernetes manages application pods and deployments, including replacement of a pod terminated during the PodChaos experiment.

**Metrics monitoring — Prometheus and Grafana**
Prometheus collects Kubernetes and container metrics and evaluates PromQL queries. Grafana visualizes resource usage and pod behavior. Custom recording rules provide reusable CPU and memory series.

**Distributed tracing — OpenTelemetry**
Selected Online Boutique services export OTLP traces to an OpenTelemetry Collector. The Collector uses the `span_metrics` connector to derive metrics from spans and exposes the resulting metrics on a Prometheus scrape endpoint. Prometheus discovers that endpoint through a ServiceMonitor.

**Fault injection — Chaos Mesh**
Chaos Mesh is installed in the local cluster and is used to execute a `PodChaos` experiment against one `cartservice` pod. The experiment is used to observe Kubernetes workload replacement and the associated changes in metrics.

**Recovery orchestrator — FastAPI**
The Python orchestrator exposes REST endpoints. It queries Prometheus for CPU data, communicates with the Kubernetes API to inspect pods and perform explicit deployment operations, and uses SQLite to persist incident records.

### 3.2 Component interaction

The Phase 1 component relationships are summarized below:

```text
Online Boutique services
   |                         \
   | OTLP traces              \ Kubernetes workload state
   v                           v
OpenTelemetry Collector      Kubernetes API
   |                           ^
   | span-derived metrics      | pod inspection / deployment operations
   v                           |
Prometheus <---------------- FastAPI Orchestrator
   |                           |
   | metrics                   | incident records
   v                           v
Grafana                      SQLite

Chaos Mesh -- PodChaos --> cartservice pod
                              |
                              v
                     Kubernetes replacement pod
```

The diagram describes the implemented integrations and experiment path. It does not imply that Prometheus alerts automatically trigger the orchestrator or that an automated diagnosis-and-recovery loop is already operating.

### 3.3 Intended recovery workflow

The broader project is intended to progress toward:

**Detection → Diagnosis → Policy Decision → Recovery Action → Verification → Fallback**

At the current stage, the individual operational interfaces and experimental infrastructure exist, but the full workflow is not connected as an automatic pipeline.

## 4. Development and Runtime Environment

The Phase 1 environment was recorded as follows:

| Component | Configuration |
|---|---|
| Host operating system | Arch Linux |
| Host memory | 16 GB DDR5 |
| Container platform | Docker |
| Docker version | 29.9.1 |
| Kubernetes distribution | Minikube |
| Minikube version | v1.38.1 |
| Minikube driver | Docker |
| Minikube CPUs | 4 |
| Minikube memory | 8192 MB |
| Kubernetes version | v1.35.1 |
| Helm version | v4.3.0 |
| Cluster topology | One node; the Minikube node acts as control plane and worker |

This is a local experimental cluster. It is not a production or multi-node deployment.

### 4.1 Namespaces and principal workloads

- `default`: Online Boutique application workloads.
- `monitoring`: Prometheus/Grafana stack and OpenTelemetry Collector resources.
- `chaos-mesh`: Chaos Mesh components.

The monitoring Helm release is named `kps` and is installed in the `monitoring` namespace.

## 5. Reference Application Deployment

### 5.1 Application version and deployment manifest

The reference application is Google Online Boutique version `v0.10.7`. Its Kubernetes manifest is stored in:

```text
deploy/online-boutique.yaml
```

The deployment is managed through the Kustomize configuration in `deploy/kustomization.yaml`. The Kustomize overlay applies configuration patches without editing the upstream application manifest directly.

### 5.2 Initial deployment verification

The application deployment was verified as follows:

- All 12 application pods reached `1/1 Running`.
- The frontend was accessed through Kubernetes port forwarding.
- Product browsing was tested.
- An item was added to the shopping cart.
- Checkout was completed successfully.

The initial deployment reached the 12-pod running state in approximately 5.5 minutes; image downloads accounted for most of the startup time.

Evidence:

- `docs/img/pods-running.png` — application pod status.
- `docs/img/shop-home.png` — Online Boutique frontend.

## 6. Metrics Monitoring with Prometheus and Grafana

### 6.1 Deployment

Prometheus and Grafana were installed using the Prometheus community `kube-prometheus-stack` Helm chart. The Helm release is `kps` in namespace `monitoring`.

Configuration is maintained in:

```text
telemetry/values.yaml
telemetry/custom-rules.yaml
```

### 6.2 Collected resource metrics

The monitoring setup collects Kubernetes and container metrics used to observe:

- CPU usage.
- Memory working set.
- Container and pod restart behavior.
- Pod-level resource behavior during workload changes and fault injection.

Custom Prometheus recording rules include CPU usage calculated with a five-minute rate and an instant-rate series, as well as container memory working set. The five-minute CPU recording rule used by the orchestrator is:

```promql
node_namespace_pod_container:container_cpu_usage_seconds_total:sum_rate5m
```

The recording rules aggregate measurements using Kubernetes identity labels such as namespace, pod, and node. The exact rule definitions are maintained in `telemetry/custom-rules.yaml`.

### 6.3 Grafana usage

Grafana is used to inspect resource usage over time. During the `cartservice` PodChaos experiment, Grafana was used to compare the resource series associated with the terminated pod and its replacement. The selected CPU-and-memory screenshot is:

```text
docs/img/cartservice-podchaos-cpu-memory.png
```

## 7. Distributed Tracing and OpenTelemetry

### 7.1 OpenTelemetry Collector deployment

An OpenTelemetry Collector Contrib instance is deployed in namespace `monitoring` using image:

```text
otel/opentelemetry-collector-contrib:0.166.0
```

The Collector is configured with:

- OTLP receiver using gRPC on `0.0.0.0:4317`.
- Batch processor.
- `span_metrics` connector with a 15-second metrics flush interval.
- Prometheus exporter listening on `0.0.0.0:8889`.

The Collector's Kubernetes resources are maintained in:

```text
telemetry/opentelemetry/collector-config.yaml
telemetry/opentelemetry/collector-deployment.yaml
telemetry/opentelemetry/collector-servicemonitor.yaml
telemetry/opentelemetry/kustomization.yaml
```

The Kustomize configuration generates the ConfigMap from `collector-config.yaml`, avoiding a separately maintained duplicate ConfigMap manifest. The Collector Deployment mounts this ConfigMap at `/etc/otelcol-contrib` and reads `config.yaml` from that directory.

The Collector Service exposes:

| Port | Protocol / purpose |
|---|---|
| 4317 | OTLP over gRPC; receives application traces |
| 8889 | Prometheus metrics endpoint |

A ServiceMonitor in namespace `monitoring` selects the Collector Service and scrapes its `prometheus` port at `/metrics` every 15 seconds. The ServiceMonitor carries the label `release: kps` so it is selected by the monitoring stack.

### 7.2 Application tracing configuration

Tracing is enabled for the following seven Online Boutique services:

- `frontend`
- `checkoutservice`
- `currencyservice`
- `emailservice`
- `paymentservice`
- `productcatalogservice`
- `recommendationservice`

The configuration is applied through `deploy/tracing-patches.yaml`, selected by the label selector in `deploy/kustomization.yaml`.

The patch configures these environment variables in the application container:

| Variable | Value or source | Purpose |
|---|---|---|
| `ENABLE_TRACING` | `1` | Enables tracing in the supported service |
| `COLLECTOR_SERVICE_ADDR` | `opentelemetry-collector.monitoring.svc.cluster.local:4317` | Sends OTLP traces to the Collector Service |
| `OTEL_SERVICE_NAME` | Pod label `app`, through the Kubernetes downward API | Identifies the emitting service in trace data |

The Kustomize rendering was checked before applying the configuration. The rendered manifests contained seven tracing-enabled service deployments. The updated deployments completed their rollouts, and the Collector metrics endpoint showed span metrics for the seven configured service names.

### 7.3 Span-derived metrics

The Collector's `span_metrics` connector derives metrics from received spans. The Prometheus exporter exposes metrics including:

```text
traces_span_metrics_calls_total
traces_span_metrics_duration_milliseconds_bucket
traces_span_metrics_duration_milliseconds_count
traces_span_metrics_duration_milliseconds_sum
```

These metrics support service-level call counts, duration histograms, and latency calculations. The current setup uses server spans for the frontend and checkoutservice latency baseline, excluding gRPC health-check spans.

### 7.4 Latency and error-measurement interpretation

P95 latency was calculated from the span duration histogram using `histogram_quantile(0.95, ...)` over rate-adjusted histogram buckets. The normal-operation P95 values recorded during the 14-hour baseline were:

| Service | Span | P95 latency |
|---|---|---:|
| `frontend` | GET | 49.66 ms |
| `frontend` | POST | 43.36 ms |
| `checkoutservice` | PlaceOrder | 48.75 ms |

The corresponding recorded server-span error rates were:

| Service | Span | Recorded error rate |
|---|---|---:|
| `frontend` | GET | 0% |
| `frontend` | POST | 0.0695% |
| `checkoutservice` | PlaceOrder | 0.4235% |

These values represent span status measurements using `STATUS_CODE_ERROR`. They are not equivalent to the overall HTTP failure rate or a complete business-transaction error rate. Application-level failures are not necessarily represented as span errors by every instrumentation path. The full queries, observations, and limitations are documented in `docs/baseline.md`.

## 8. EmailService Startup Probe Adjustment

During the tracing rollout, `emailservice` experienced repeated restarts associated with startup-time readiness and liveness probe failures. The previous probe settings used short timeouts and began checking the service immediately, before it had consistently completed initialization.

A startup probe was added through:

```text
deploy/emailservice-startup-probe.yaml
```

The probe uses the gRPC health check on port `8080` with the following settings:

```yaml
startupProbe:
  grpc:
    port: 8080
  periodSeconds: 5
  timeoutSeconds: 2
  failureThreshold: 24
```

The patch is included in `deploy/kustomization.yaml` and targets only the `emailservice` Deployment. The startup probe gives the service additional time to initialize before the regular readiness and liveness checks take effect.

After applying the patch, the replacement EmailService pod reached `1/1 Running`. Its restart count remained zero during the subsequent observation period, which included the 14-hour baseline window. The startup probe therefore addressed the observed startup-related restart behavior in the tested environment.

## 9. Fault Injection with Chaos Mesh

### 9.1 Installation and configuration

Chaos Mesh version `2.8.8` was installed in namespace `chaos-mesh` using Helm. The local cluster configuration is stored in:

```text
telemetry/chaos-mesh-values.yaml
```

The configuration uses the Docker runtime and the Docker socket path:

```text
/var/run/docker.sock
```

Dashboard security mode was disabled for this local experimental cluster. This setting is specific to the isolated local testing environment and should not be copied to a shared or production cluster without an appropriate security design.

### 9.2 PodChaos experiment

The experiment manifest is:

```text
telemetry/chaos/pod-kill-cartservice.yaml
```

It defines a `PodChaos` experiment with the `pod-kill` action, selecting one pod in namespace `default` with the application label `app=cartservice`.

The experiment was applied while Kubernetes pod state and Grafana metrics were monitored.

### 9.3 Observed behavior

The experiment demonstrated the following sequence:

1. The selected cartservice pod was terminated and entered the Kubernetes termination process.
2. The cartservice Deployment controller created a replacement pod to satisfy the desired replica count.
3. The replacement pod reached the `Running` and ready state.
4. Grafana showed the resource series for the old pod ending and a new series for the replacement pod appearing.
5. The replacement pod's CPU usage increased during startup and then settled. Its memory usage also increased as the service initialized.
6. A cart operation through the application was successful after the replacement pod became available.

The selected screenshot, `docs/img/cartservice-podchaos-cpu-memory.png`, displays CPU and memory behavior for the old and replacement cartservice pods. It is the primary visual evidence retained for this experiment.

### 9.4 Interpretation

This experiment demonstrates Kubernetes workload replacement after a controlled pod kill and shows how Prometheus/Grafana expose the resource behavior around the event.

It does not demonstrate that the Verified Recovery orchestrator detected the failure or initiated the replacement. The failure was injected by Chaos Mesh, and the replacement was performed by Kubernetes' Deployment controller.

### 9.5 Network-delay experiment

A controlled network-delay experiment evaluated application behavior under communication degradation between CartService and Frontend.

**Experiment configuration**

| Parameter | Value |
|---|---|
| Experiment ID | `sf-cartservice-network-delay-100ms-20261218T194420Z` |
| Fault type | Network delay |
| Direction | CartService to Frontend |
| Added delay | 100 ms |
| Jitter | 10 ms |
| Injection duration | 180 seconds |
| Collection duration | Approximately 15 minutes |
| Healthy baseline | Approximately 6 minutes |

The experiment runner was `ai/data_collection/experiments/run_frontend_cartservice_network_delay.sh`. The runtime NetworkChaos configuration selected CartService as the source and Frontend as the target. Chaos Mesh confirmed successful injection into both selected pods.

**Application-level observations**

A probe issued a cart request every five seconds and recorded 181 HTTP samples.

| Metric | Healthy baseline | During injection | After recovery |
|---|---:|---:|---:|
| Samples | 80 | 36 | 65 |
| Median latency | 31.45 ms | 132.60 ms | 30.78 ms |
| P90 latency | 39.42 ms | 140.89 ms | 36.71 ms |
| P95 latency | 51.86 ms | 167.40 ms | 37.47 ms |

Median latency increased by approximately 101 ms during injection, reaching 4.22 times its baseline value. After the fault was removed, median latency returned to approximately its baseline level.

All 181 requests returned HTTP 200. No non-200 responses or transport errors were recorded. Kubernetes readiness and endpoint availability remained healthy.

**Injection and recovery verification**

The experiment events and Chaos Mesh status snapshots confirmed that:

1. The network delay was successfully injected into both selected pods.
2. The configured 180-second duration elapsed.
3. The NetworkChaos resource was deleted, and Chaos Mesh reported both pods recovered.
4. Frontend and CartService deployments were verified ready, with available endpoints.
5. Five consecutive HTTP 200 responses were obtained during the application recovery check.

The Prometheus collector recorded 31 telemetry observations. Both kube-state-metrics and cAdvisor remained available throughout collection.

**Interpretation**

The experiment demonstrates that an application can remain available and return successful HTTP responses while experiencing substantial latency degradation. Kubernetes readiness and HTTP status alone did not reveal the performance problem; application-level latency measurements were necessary to detect it.

This provides evidence for including latency-related signals in the Verified Recovery detection stage, alongside workload health and availability metrics.

Recovery followed expiration and removal of the Chaos Mesh fault. This experiment does not demonstrate recovery initiated by the Verified Recovery orchestrator.

## 10. Workload Generation and Normal-Operation Baseline

### 10.1 Workload generator

The Online Boutique deployment includes its own Locust-based load generator. It was retained for Phase 1 workload generation; no separate load-generator application was required.

The observed configuration was:

| Variable | Value | Meaning |
|---|---:|---|
| `FRONTEND_ADDR` | `frontend:80` | Frontend address used by the load generator |
| `USERS` | `10` | Maximum simulated users |
| `RATE` | `1` | User spawn rate: one new user per second until the configured user count is reached |

The spawn rate is not a request-per-second setting. The built-in Locust workload performs application actions such as opening the home page, changing currency, browsing products, adding items to the cart, viewing the cart, and checking out.

### 10.2 Baseline observation

A normal-operation observation window of approximately 14 hours was collected. During the window, the 12 Online Boutique application pods remained running, with no new pod restarts recorded within that observation window. The load-generator process remained active during the measurement period. A recommendationservice restart had occurred before the observation window began and was not counted as a restart during the baseline interval.

The recorded aggregate resource averages across the 12 application pods were approximately:

- **CPU:** 82.3 millicores.
- **Memory working set:** 526.7 MiB.

The frontend and checkoutservice P95 latency and recorded server-span error rates are listed in Section 7.4. The full per-pod CPU and memory values, PromQL expressions, observation details, span counts, and known limitations are maintained in:

```text
docs/baseline.md
```

### 10.3 Known synthetic payment-input failures

The payment-service logs contained 21 `UnacceptedCreditCard` validation errors during the 14-hour log query. The errors indicated that generated card numbers were identified as `visa_electron`, which the reference PaymentService rejects because it accepts Visa or MasterCard rather than Visa Electron.

These are synthetic test-input validation failures, not evidence by themselves of infrastructure instability. They are recorded as a workload limitation because they can contribute to checkout failures during baseline traffic. The span-status error measurements must therefore be interpreted separately from overall HTTP or business-level failure rates.

## 11. Recovery Orchestrator

### 11.1 Application structure

The orchestrator is a modular Python application implemented with FastAPI. Its main entry point is:

```text
orchestrator/app/main.py
```

Configuration is managed in:

```text
orchestrator/app/config.py
```

The application initializes its integrations during startup and makes them available to API routes through application state. The principal integrations are:

- `KubernetesIntegration`
- `PrometheusIntegration`
- `IncidentStore`

The API routes are separated by responsibility under `orchestrator/app/api/routes/`.

### 11.2 Health endpoint

**Method and path:** `GET /health`

Checks whether the orchestrator API is running.

Example response:

```json
{
  "status": "ok"
}
```

### 11.3 Pod inspection endpoint

**Method and path:** `GET /pods`
**Optional query parameter:** `namespace`

Retrieves pod information from the Kubernetes API. The returned data includes pod name, pod phase, and total container restart count.

Example request:

```http
GET /pods?namespace=default
```

### 11.4 CPU metrics endpoint

**Method and path:** `GET /cpu`
**Optional query parameter:** `namespace`

Retrieves CPU usage data from Prometheus for the requested namespace. The integration validates the namespace, queries the custom five-minute CPU recording rule through the Prometheus HTTP API, checks the response, and converts the returned samples into structured data.

The returned information includes namespace, pod, node, and CPU usage in cores. Live queries were verified against the `default` and `monitoring` namespaces.

### 11.5 Deployment restart endpoint

**Method and path:** `POST /deployments/{namespace}/{name}/restart`

Requests a rolling restart of a Kubernetes Deployment by patching its pod template with a new `kubectl.kubernetes.io/restartedAt` annotation. Kubernetes detects the pod-template change and starts a rollout.

### 11.6 Deployment scaling endpoint

**Method and path:** `PATCH /deployments/{namespace}/{name}/scale`

Changes the desired replica count for a Deployment. The request body contains the desired replica count, for example:

```json
{
  "replicas": 2
}
```

The endpoint validates the replica count and submits a patch to the Kubernetes API. Negative replica counts are rejected.

### 11.7 API endpoint summary

| Method | Endpoint | Function |
|---|---|---|
| `GET` | `/health` | Check orchestrator API health |
| `GET` | `/pods` | List pod state and restart information |
| `GET` | `/cpu` | Query pod-level CPU usage from Prometheus |
| `POST` | `/deployments/{namespace}/{name}/restart` | Request a Deployment rollout restart |
| `PATCH` | `/deployments/{namespace}/{name}/scale` | Change desired Deployment replicas |
| `POST` | `/incidents` | Create an incident record |
| `GET` | `/incidents` | List incident records with pagination |
| `GET` | `/incidents/{incident_id}` | Retrieve one incident record |

FastAPI exposes interactive API documentation at `/docs` when the service is running.

## 12. Incident Persistence

### 12.1 Storage implementation

Incident records are stored in SQLite. The implementation is located at:

```text
orchestrator/app/integrations/incident_store.py
```

The default local database path is:

```text
data/incidents.db
```

The database is runtime data and is not part of the source-controlled implementation.

### 12.2 Incident record fields

The `incidents` table contains the following information:

| Field | Description |
|---|---|
| `id` | Unique incident identifier |
| `created_at` | UTC creation timestamp |
| `namespace` | Kubernetes namespace |
| `resource_type` | Type of affected resource |
| `resource_name` | Name of affected resource |
| `trigger` | Incident trigger information |
| `diagnosis` | Diagnosis information, if supplied |
| `action` | Action information, if supplied |
| `status` | Incident status |
| `details` | Optional additional details stored as JSON |

The store supports incident creation, retrieval by ID, and paginated listing. SQL statements use parameters, and additional details are stored as JSON.

### 12.3 Current integration boundary

Incident records are currently created explicitly through the API. They are not automatically generated from Prometheus alerts or Kubernetes events and are not yet automatically connected to a detection, diagnosis, or recovery pipeline.

## 13. Testing and Verification

### 13.1 Automated tests

Pytest is used for unit testing. The existing unit-test modules cover:

- Incident storage behavior.
- Kubernetes integration behavior.
- Prometheus integration behavior.

The complete test suite was run after implementing the previously skipped Kubernetes integration tests:

```bash
PYTHONPATH=. .venv/bin/python -m pytest -v
```

The latest verified result is **34 passed in 2.36 seconds, with 0 skipped tests**. The Kubernetes integration test module was also run independently and reported **16 passed**. The tests cover pod listing, deployment restart patch construction and timestamps, deployment scaling, replica-count validation, and propagation of Kubernetes API failures, in addition to the Prometheus and incident-storage tests.

### 13.2 Live API checks

The following live API behaviors were previously verified against the Minikube environment:

| Operation | Recorded result |
|---|---|
| `GET /health` | HTTP 200 |
| `GET /pods` | Returned Kubernetes pod information |
| `GET /cpu` | Returned metrics for tested namespaces |
| Deployment restart | Tested against `frontend` |
| Deployment scaling | Tested against `frontend` |
| Incident creation | HTTP 201 |
| Incident listing | HTTP 200 |
| Incident retrieval | HTTP 200 |
| Retrieval of nonexistent incident | HTTP 404 |
| Incident persistence after API restart | Verified |

### 13.3 Orchestrator scaling demonstration

A separate operational demonstration tested the orchestrator's Deployment scaling endpoint against `cartservice` in namespace `default`.

1. The Deployment initially had one replica.
2. `PATCH /deployments/default/cartservice/scale` was called with `{"replicas": 0}`.
3. The orchestrator returned HTTP 200, Kubernetes showed zero desired and available replicas, and no cartservice pod remained.
4. The same endpoint was called with `{"replicas": 1}`.
5. The orchestrator returned HTTP 200, Kubernetes completed the rollout, and a new cartservice pod reached `1/1 Running`.
6. The frontend was accessed using `kubectl port-forward svc/frontend 8080:80`.
7. Product browsing and adding an item to the cart worked after cartservice was restored.

This demonstration verifies explicit deployment control through the orchestrator API and a subsequent functional check. It is separate from the Chaos Mesh PodChaos experiment described in Section 9. Neither demonstration represents an automatically triggered recovery workflow.

## 14. Repository Layout

The relevant source-controlled structure at the end of the Phase 1 cleanup is:

```text
verified-recovery/
├── README.md
├── deploy/
│   ├── emailservice-startup-probe.yaml
│   ├── kustomization.yaml
│   ├── online-boutique.yaml
│   └── tracing-patches.yaml
├── docs/
│   ├── baseline.md
│   ├── technical-documentation.md
│   └── img/
│       ├── cartservice-podchaos-cpu-memory.png
│       ├── pods-running.png
│       └── shop-home.png
├── orchestrator/
│   ├── app/
│   │   ├── api/
│   │   │   └── routes/
│   │   ├── integrations/
│   │   ├── config.py
│   │   └── main.py
│   ├── tests/
│   │   └── unit/
│   ├── requirements.txt
│   └── requirements-dev.txt
└── telemetry/
    ├── chaos/
    │   └── pod-kill-cartservice.yaml
    ├── chaos-mesh-values.yaml
    ├── custom-rules.yaml
    ├── opentelemetry/
    │   ├── collector-config.yaml
    │   ├── collector-deployment.yaml
    │   ├── collector-servicemonitor.yaml
    │   └── kustomization.yaml
    └── values.yaml
```

Local runtime files such as `.env`, `data/incidents.db`, Python bytecode caches, virtual environments, and pytest caches are excluded from version control.

## 15. Current Technical Boundaries

The following capabilities are not implemented as an automated end-to-end system at this stage:

1. Automatic failure or degradation detection that creates incidents.
2. Automated root-cause diagnosis across application services.
3. AI-assisted prediction of system behavior or recovery-action effectiveness.
4. Deterministic policy evaluation that selects an approved recovery action from detected incidents.
5. Automatic invocation of recovery actions based on policy decisions.
6. Automated application-level verification integrated into the orchestrator's recovery workflow.
7. Automatic fallback when a recovery attempt is unsuccessful.
8. Automatic audit-record creation for a complete recovery cycle.

The current orchestrator exposes operational APIs and persistent incident storage. Prometheus/Grafana and OpenTelemetry provide observability, while Chaos Mesh provides a way to inject a controlled pod failure. These components have been implemented and exercised individually, but they are not yet connected into the complete automated recovery pipeline.

## 16. Conclusion

Phase 1 established a working Kubernetes-based experimental environment for Verified Recovery. Online Boutique is deployed and functionally tested; Prometheus and Grafana collect and display infrastructure metrics; selected application services export traces to an OpenTelemetry Collector; Chaos Mesh can inject a controlled cartservice pod failure; and a 14-hour normal-operation baseline has been recorded.

The FastAPI orchestrator provides interfaces for pod inspection, CPU metric retrieval, deployment restart and scaling, and incident storage. Its deployment operations were tested against the live cluster, including a cartservice scale-down and restoration followed by a functional check through the frontend.

These results establish the application environment, monitoring and tracing pipeline, fault-injection capability, baseline measurements, and operational API foundation needed for subsequent development. They do not constitute a completed autonomous recovery system: automatic detection, diagnosis, policy selection, recovery orchestration, integrated verification, and fallback remain outside the implemented Phase 1 capability.
