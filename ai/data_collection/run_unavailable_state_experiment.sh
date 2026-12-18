#!/usr/bin/env bash
set -Eeuo pipefail

# Run from anywhere inside the verified-recovery Git repository.
ROOT="$(git rev-parse --show-toplevel 2>/dev/null)" || {
  echo "ERROR: Run this script from inside the verified-recovery repository."
  exit 1
}
cd "$ROOT"

NAMESPACE="default"
DEPLOYMENT="cartservice"
ORCHESTRATOR_URL="http://127.0.0.1:8000"
PROMETHEUS_URL="http://127.0.0.1:9090"
COLLECTOR="ai/data_collection/collect_prometheus.py"
RAW_DIR="ai/data_collection/raw"

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
EXPERIMENT_ID="sf-cartservice-unavailable-${STAMP}"
EVENTS_FILE="${RAW_DIR}/${EXPERIMENT_ID}.events.csv"

record_event() {
  local event="$1"
  local details="$2"
  printf '%s,%s,%s\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$event" "$details" \
    >> "$EVENTS_FILE"
}

ready_endpoint_count() {
  kubectl get endpointslices -n "$NAMESPACE" \
    -l "kubernetes.io/service-name=${DEPLOYMENT}" \
    -o jsonpath='{range .items[*].endpoints[*]}{.conditions.ready}{"\n"}{end}' \
    | awk '$0 == "true" { count++ } END { print count+0 }'
}

restore_one_replica() {
  echo "Restoring ${DEPLOYMENT} to one replica..."
  record_event "safety_restore_requested" "restore_one_replica"

  # Prefer the project's orchestrator API. Fall back to kubectl only if
  # the API is unavailable, so an interrupted experiment does not leave
  # cartservice scaled to zero.
  if ! curl -fsS -X PATCH \
      "${ORCHESTRATOR_URL}/deployments/${NAMESPACE}/${DEPLOYMENT}/scale" \
      -H "Content-Type: application/json" \
      -d '{"replicas":1}'; then
    echo "Orchestrator request failed; using kubectl as a safety fallback."
    kubectl scale "deployment/${DEPLOYMENT}" \
      -n "$NAMESPACE" --replicas=1
  fi

  kubectl rollout status "deployment/${DEPLOYMENT}" \
    -n "$NAMESPACE" --timeout=180s

  local desired ready endpoints
  desired="$(kubectl get deployment "$DEPLOYMENT" -n "$NAMESPACE" \
    -o jsonpath='{.spec.replicas}')"
  ready="$(kubectl get deployment "$DEPLOYMENT" -n "$NAMESPACE" \
    -o jsonpath='{.status.readyReplicas}')"
  ready="${ready:-0}"
  endpoints="$(ready_endpoint_count)"

  if [[ "$desired" != "1" || "$ready" != "1" || "$endpoints" -lt 1 ]]; then
    record_event "safety_restore_verification_failed" \
      "desired_${desired}_ready_${ready}_endpoints_${endpoints}"
    echo "ERROR: Cartservice did not verify as 1/1 Ready with a ready endpoint."
    return 1
  fi

  record_event "safety_restore_verified" "one_ready_replica_and_endpoint"
  echo "Cartservice restored: 1/1 Ready; ready endpoints=${endpoints}."
}

COMPLETED=0
cleanup_on_exit() {
  local exit_code=$?
  trap - EXIT INT TERM
  set +e

  if [[ "$COMPLETED" != "1" ]]; then
    echo
    echo "Experiment did not complete. Recording abort and attempting safety restore."
    if [[ -f "$EVENTS_FILE" ]]; then
      record_event "experiment_aborted" "automatic_safety_restore"
      restore_one_replica
    else
      # This branch should only be reached if setup failed before the event
      # log was created. Do not alter the cluster in that case.
      echo "No experiment log was created; no cluster change was made."
    fi
  fi

  exit "$exit_code"
}
trap cleanup_on_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "=== Preflight ==="
[[ -f "$COLLECTOR" ]] || {
  echo "ERROR: Collector not found: $COLLECTOR"
  exit 1
}
mkdir -p "$RAW_DIR"
[[ ! -e "$EVENTS_FILE" ]] || {
  echo "ERROR: Event log already exists: $EVENTS_FILE"
  exit 1
}

curl -fsS "${PROMETHEUS_URL}/-/ready" >/dev/null || {
  echo "ERROR: Prometheus is not reachable at ${PROMETHEUS_URL}."
  exit 1
}
curl -fsS "${ORCHESTRATOR_URL}/health" >/dev/null || {
  echo "ERROR: Orchestrator is not reachable at ${ORCHESTRATOR_URL}."
  exit 1
}

desired="$(kubectl get deployment "$DEPLOYMENT" -n "$NAMESPACE" \
  -o jsonpath='{.spec.replicas}')"
ready="$(kubectl get deployment "$DEPLOYMENT" -n "$NAMESPACE" \
  -o jsonpath='{.status.readyReplicas}')"
ready="${ready:-0}"
endpoints="$(ready_endpoint_count)"

if [[ "$desired" != "1" || "$ready" != "1" || "$endpoints" -lt 1 ]]; then
  echo "ERROR: Expected cartservice at 1 desired / 1 Ready / at least 1 ready endpoint."
  echo "Found desired=${desired}, ready=${ready}, endpoints=${endpoints}."
  exit 1
fi

CSV_FILE="${RAW_DIR}/${EXPERIMENT_ID}.csv"
METADATA_FILE="${RAW_DIR}/${EXPERIMENT_ID}.metadata.json"
[[ ! -e "$CSV_FILE" && ! -e "$METADATA_FILE" ]] || {
  echo "ERROR: A raw output file for ${EXPERIMENT_ID} already exists."
  exit 1
}

printf 'timestamp_utc,event,details\n' > "$EVENTS_FILE"
record_event "experiment_started" "stable_unavailable_state_collection"

echo "Experiment ID: ${EXPERIMENT_ID}"
echo "Initial state: cartservice 1/1 Ready, ready endpoints=${endpoints}"
echo "Prometheus and orchestrator are reachable."

echo
echo "=== Injecting controlled Service failure ==="
record_event "fault_injection_requested" "scale_to_zero"
curl -fsS -X PATCH \
  "${ORCHESTRATOR_URL}/deployments/${NAMESPACE}/${DEPLOYMENT}/scale" \
  -H "Content-Type: application/json" \
  -d '{"replicas":0}'
echo

echo "Waiting up to 120 seconds for zero Ready replicas and zero ready endpoints..."
confirmed=0
deadline=$((SECONDS + 120))
while (( SECONDS < deadline )); do
  desired="$(kubectl get deployment "$DEPLOYMENT" -n "$NAMESPACE" \
    -o jsonpath='{.spec.replicas}')"
  ready="$(kubectl get deployment "$DEPLOYMENT" -n "$NAMESPACE" \
    -o jsonpath='{.status.readyReplicas}')"
  ready="${ready:-0}"
  endpoints="$(ready_endpoint_count)"

  if [[ "$desired" == "0" && "$ready" == "0" && "$endpoints" == "0" ]]; then
    confirmed=1
    break
  fi
  sleep 2
done

if [[ "$confirmed" != "1" ]]; then
  record_event "failure_confirmation_timeout" \
    "desired_${desired}_ready_${ready}_endpoints_${endpoints}"
  echo "ERROR: Service failure was not confirmed."
  exit 1
fi

record_event "failure_confirmed" "zero_ready_replicas_and_endpoints"
echo "Failure confirmed."

echo
echo "=== Waiting 5 minutes for stale measurements to expire ==="
sleep 300
record_event "stale_metrics_wait_completed" "five_minute_wait"

echo
echo "=== Collecting 12 minutes of stable-unavailable telemetry ==="
python "$COLLECTOR" \
  --prometheus-url "$PROMETHEUS_URL" \
  --duration-minutes 12 \
  --interval-seconds 30 \
  --experiment-id "$EXPERIMENT_ID" \
  --phase stable_unavailable_state \
  --scenario "Service failure" \
  --output-dir "$RAW_DIR"

echo
echo "=== Validating unavailable-state telemetry ==="
python - "$CSV_FILE" <<'PY'
import csv
import sys
from datetime import datetime
from pathlib import Path

path = Path(sys.argv[1])
with path.open(newline="") as stream:
    rows = list(csv.DictReader(stream))

if len(rows) != 25:
    raise SystemExit(f"ERROR: Expected 25 observations, found {len(rows)}")

required = {
    "scheduled_at_utc",
    "ready_pod_count",
    "ready_endpoint_count",
    "container_restarts_last_5m",
    "cpu_cores",
    "memory_bytes",
    "kube_state_metrics_up",
    "cadvisor_up",
}
if not rows or not required.issubset(rows[0]):
    missing = required - set(rows[0] if rows else [])
    raise SystemExit(f"ERROR: Missing CSV fields: {sorted(missing)}")

times = [
    datetime.fromisoformat(row["scheduled_at_utc"].replace("Z", "+00:00"))
    for row in rows
]
for previous, current in zip(times, times[1:]):
    if (current - previous).total_seconds() != 30:
        raise SystemExit("ERROR: Sampling interval was not consistently 30 seconds.")

for index, row in enumerate(rows, start=1):
    if float(row["ready_pod_count"]) != 0:
        raise SystemExit(f"ERROR: Observation {index} has a Ready pod.")
    if float(row["ready_endpoint_count"]) != 0:
        raise SystemExit(f"ERROR: Observation {index} has a ready endpoint.")
    if float(row["kube_state_metrics_up"]) != 1:
        raise SystemExit(f"ERROR: kube-state-metrics unavailable at observation {index}.")
    if float(row["cadvisor_up"]) != 1:
        raise SystemExit(f"ERROR: cAdvisor unavailable at observation {index}.")
    for field in ("container_restarts_last_5m", "cpu_cores", "memory_bytes"):
        value = float(row[field])
        if value < 0:
            raise SystemExit(f"ERROR: Negative {field} at observation {index}.")

print("UNAVAILABLE-STATE VALIDATION PASSED")
print("Observations: 25")
print("Ready pods: 0 in every observation")
print("Ready endpoints: 0 in every observation")
print("Monitoring targets: healthy in every observation")
print("Sampling interval: 30 seconds")
PY

record_event "collection_completed" "25_validated_unavailable_observations"

echo
echo "=== Restoring cartservice to its original one replica ==="
restore_one_replica
record_event "experiment_completed" "stable_unavailable_state_collection_and_restore"

COMPLETED=1

echo
echo "=== EXPERIMENT COMPLETED ==="
echo "Experiment ID: ${EXPERIMENT_ID}"
echo "Telemetry CSV: ${CSV_FILE}"
echo "Metadata: ${METADATA_FILE}"
echo "Event log: ${EVENTS_FILE}"
echo
cat "$EVENTS_FILE"
