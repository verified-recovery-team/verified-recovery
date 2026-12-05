# Verified Recovery

**A deterministic, policy-guided resilience orchestrator for distributed applications.**

## Overview

Verified Recovery is a project focused on improving the resilience and recoverability of distributed applications.

Distributed applications consist of multiple services that communicate with one another. A failure or degradation in one service can affect dependent services and reduce the availability of the entire application.

Kubernetes provides infrastructure-level self-healing capabilities, such as restarting failed containers and maintaining the desired number of replicas. Verified Recovery aims to build an additional application-level recovery layer that can observe system conditions, diagnose failures, select controlled recovery actions, and verify whether recovery was successful.

The intended recovery workflow is:

**Detection → Diagnosis → Policy Decision → Recovery Action → Verification → Fallback**

The current implementation establishes the infrastructure, monitoring, fault-injection, and operational foundations required for this workflow.

## Current Implementation

### Distributed Application

- Deployed Google's Online Boutique v0.10.7 on Kubernetes using Minikube.
- Running 12 microservices.
- Verified product browsing, cart operations, and checkout.
- Retained the application's built-in Locust load generator for workload generation.

### Infrastructure Monitoring

- Deployed Prometheus and Grafana using kube-prometheus-stack.
- Configured custom Prometheus recording rules for CPU and memory metrics.
- Created a monitoring integration that allows the orchestrator to retrieve CPU usage from Prometheus.

### Distributed Tracing

- Deployed an OpenTelemetry Collector using the contrib distribution.
- Enabled tracing in seven Online Boutique services.
- Configured the Collector to receive OTLP traces.
- Generated span metrics and exposed them through a Prometheus-compatible endpoint.
- Registered the Collector metrics endpoint with Prometheus using a ServiceMonitor.

### Fault Injection

- Installed Chaos Mesh 2.8.8.
- Implemented a `PodChaos` experiment targeting one cartservice pod.
- Observed Kubernetes replacing the terminated pod.
- Captured CPU and memory behavior during the experiment using Grafana.
- Verified that the application recovered sufficiently for a cart operation to succeed.

### Recovery Orchestrator

Implemented a modular Python application using FastAPI.

The current API supports:

- Kubernetes pod inspection.
- CPU metrics retrieval from Prometheus.
- Deployment rolling restarts.
- Deployment replica scaling.
- Incident creation and retrieval.

Incident information is stored persistently using SQLite.

### Additional Configuration

- Added Kustomize-based deployment patches for enabling tracing in the reference application.
- Added a startup probe to EmailService after identifying repeated startup-related probe failures.

## Architecture

The current environment consists of the following components:

| Component | Responsibility |
|---|---|
| Online Boutique | Reference distributed microservices application |
| Kubernetes | Workload orchestration and deployment management |
| Minikube | Local Kubernetes environment |
| Prometheus | Metrics collection, storage, and querying |
| Grafana | Metrics visualization |
| OpenTelemetry Collector | Trace reception and span-metric generation |
| Chaos Mesh | Controlled fault injection |
| FastAPI Orchestrator | Kubernetes and Prometheus integration through REST APIs |
| SQLite | Persistent incident storage |
| Locust | Workload generation through Online Boutique's built-in load generator |

## Implemented API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Check orchestrator health |
| GET | `/pods` | Retrieve Kubernetes pod information |
| GET | `/cpu` | Retrieve CPU metrics from Prometheus |
| POST | `/deployments/{namespace}/{name}/restart` | Restart a deployment |
| PATCH | `/deployments/{namespace}/{name}/scale` | Change deployment replica count |
| POST | `/incidents` | Create an incident record |
| GET | `/incidents` | List incident records |
| GET | `/incidents/{incident_id}` | Retrieve a specific incident |

Interactive API documentation is available at `/docs` when the orchestrator is running.

## Technologies

| Technology | Role |
|---|---|
| Python | Main implementation language |
| FastAPI | Orchestrator REST API |
| Kubernetes | Container orchestration |
| Minikube | Local Kubernetes cluster |
| Docker | Container runtime |
| Online Boutique | Reference microservices application |
| Prometheus | Metrics collection and querying |
| Grafana | Monitoring dashboards |
| OpenTelemetry | Distributed tracing and span metrics |
| Chaos Mesh | Fault injection |
| Locust | Workload generation |
| Helm | Kubernetes package management |
| Kustomize | Kubernetes configuration management |
| SQLite | Incident persistence |
| HTTPX | HTTP communication |
| Pydantic Settings | Configuration management |
| Pytest | Automated testing |

## Repository Structure

```text
verified-recovery/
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
│   │   ├── api/routes/
│   │   ├── integrations/
│   │   ├── config.py
│   │   └── main.py
│   ├── tests/
│   │   └── unit/
│   ├── requirements.txt
│   └── requirements-dev.txt
├── telemetry/
│   ├── chaos/
│   │   └── pod-kill-cartservice.yaml
│   ├── chaos-mesh-values.yaml
│   ├── custom-rules.yaml
│   ├── opentelemetry/
│   └── values.yaml
├── README.md
└── .gitignore
```

## Development Environment

The verified local environment uses:

| Component | Configuration |
|---|---|
| Operating system | Arch Linux |
| Docker | 29.9.1 |
| Minikube | v1.38.1 |
| Kubernetes | v1.35.1 |
| Helm | v4.3.0 |
| Cluster driver | Docker |
| Cluster CPUs | 4 |
| Cluster memory | 8192 MB |

## Running the Project

### Prerequisites

- Docker
- kubectl
- Minikube
- Helm
- Python 3
- Git

### 1. Start the Kubernetes Cluster

```bash
minikube start --driver=docker --cpus=4 --memory=8192
kubectl get nodes
```

### 2. Deploy Monitoring Infrastructure

Add the Prometheus community Helm repository:

```bash
helm repo add prometheus-community \
  https://prometheus-community.github.io/helm-charts

helm repo update
```

Install kube-prometheus-stack:

```bash
helm upgrade --install kps \
  prometheus-community/kube-prometheus-stack \
  --namespace monitoring \
  --create-namespace \
  --version 93.7.0 \
  --values telemetry/values.yaml
```

Apply the custom recording rules:

```bash
kubectl apply -f telemetry/custom-rules.yaml
```

### 3. Deploy the OpenTelemetry Collector

```bash
kubectl apply -k telemetry/opentelemetry/
```

### 4. Deploy Online Boutique

```bash
kubectl apply -k deploy/
```

Wait until all 12 application pods reach the Running state:

```bash
kubectl get pods -n default
```

### 5. Configure the Orchestrator

Create a local `.env` file in the repository root:

```env
PROMETHEUS_URL=http://127.0.0.1:9090
```

Create a Python virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install development dependencies:

```bash
pip install -r orchestrator/requirements-dev.txt
```

### 6. Access Prometheus

In a separate terminal:

```bash
kubectl port-forward -n monitoring \
  svc/kps-kube-prometheus-stack-prometheus 9090:9090
```

Prometheus is available at:

`http://127.0.0.1:9090`

### 7. Start the Orchestrator

From the repository root:

```bash
PYTHONPATH=. .venv/bin/uvicorn orchestrator.app.main:app \
  --host 127.0.0.1 --port 8000
```

Open the API documentation:

`http://127.0.0.1:8000/docs`

### 8. Run Unit Tests

```bash
PYTHONPATH=. .venv/bin/python -m pytest -v
```

Latest verified result:

**34 passed, 0 skipped.**

### 9. Install Chaos Mesh for Fault-Injection Experiments

Add the Chaos Mesh Helm repository:

```bash
helm repo add chaos-mesh https://charts.chaos-mesh.org
helm repo update
```

Create the namespace and install Chaos Mesh:

```bash
kubectl create namespace chaos-mesh \
  --dry-run=client -o yaml | kubectl apply -f -

helm upgrade --install chaos-mesh chaos-mesh/chaos-mesh \
  --namespace chaos-mesh \
  --version 2.8.8 \
  --values telemetry/chaos-mesh-values.yaml
```

After installation, the cartservice experiment can be applied using:

```bash
kubectl apply -f telemetry/chaos/pod-kill-cartservice.yaml
```

This experiment targets a running cartservice pod. It should only be used in an isolated experimental cluster.

## Baseline Measurements

A 14-hour normal-operation observation was performed using Online Boutique's built-in load generator, configured with 10 simulated users and a spawn rate of 1 user per second.

The collected measurements include:

- Average CPU usage.
- Average memory usage.
- P95 frontend and checkoutservice server-span latency.
- Recorded server-span error rates.
- Dependency span observations.

The detailed measurements, PromQL queries, and known workload limitations are documented in:

[`docs/baseline.md`](docs/baseline.md)

## Testing and Experimental Evidence

The implementation has been verified through:

- Unit tests for Kubernetes, Prometheus, and SQLite integrations.
- Live orchestrator API checks against Minikube.
- Online Boutique shopping and checkout operations.
- Deployment restart and scaling operations.
- Cartservice PodChaos fault injection.
- Grafana CPU and memory observations during pod replacement.
- Functional cart operation after recovery.

Screenshots and experimental evidence are stored in `docs/img/`.

## Current Development Status

### Implemented

- Kubernetes environment and reference application deployment.
- Prometheus and Grafana monitoring.
- Custom CPU and memory recording rules.
- OpenTelemetry Collector deployment and tracing configuration for seven services.
- Prometheus integration for span metrics.
- Chaos Mesh installation and cartservice PodChaos experiment.
- Normal-operation workload generation and baseline measurements.
- Modular FastAPI orchestrator.
- Kubernetes and Prometheus integrations.
- Deployment restart and scaling APIs.
- SQLite incident storage.
- Unit tests covering the implemented integrations.

### Planned Development

The following capabilities belong to the broader project objective and are not yet implemented as a complete automated workflow:

- Automated failure and degradation detection.
- Application-level diagnosis.
- Prediction of system behavior and likely recovery-action effectiveness.
- Deterministic recovery policy evaluation.
- Automated selection and execution of approved recovery actions.
- Automated post-action application-level verification.
- Fallback handling when recovery fails.
- Full integration of these capabilities into one auditable recovery workflow.

## Documentation

- [`docs/technical-documentation.md`](docs/technical-documentation.md) — Detailed implementation and architecture reference.
- [`docs/baseline.md`](docs/baseline.md) — Normal-operation measurements and PromQL queries.
- [`docs/img/`](docs/img/) — Screenshots and experimental evidence.

---

Verified Recovery is under active development. This repository documents the implemented system and its verified experimental foundations, while distinguishing them from planned capabilities.