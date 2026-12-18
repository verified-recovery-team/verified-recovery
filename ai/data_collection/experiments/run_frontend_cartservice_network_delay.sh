#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(git rev-parse --show-toplevel)" || exit 1
cd "$ROOT"

NAME="cartservice-frontend-network-delay-runner"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
EXP_ID="sf-cartservice-network-delay-100ms-${STAMP}"

RAW="ai/data_collection/raw"
COLLECTOR="ai/data_collection/collect_prometheus.py"

EVENTS="${RAW}/${EXP_ID}.events.csv"
CSV="${RAW}/${EXP_ID}.csv"
METADATA="${RAW}/${EXP_ID}.metadata.json"
LOG="${RAW}/${EXP_ID}.collector.log"
MANIFEST="${RAW}/${EXP_ID}.networkchaos.yaml"
INJECTED="${RAW}/${EXP_ID}.networkchaos-injected.yaml"
STATUS="${RAW}/${EXP_ID}.networkchaos-status.yaml"

PROMETHEUS_URL="http://127.0.0.1:9090"
APP_PROBE_URL="http://127.0.0.1:8080/cart"
APP_PROBE_CSV="${RAW}/${EXP_ID}.application-probe.csv"
APP_PROBE_LOG="${RAW}/${EXP_ID}.application-probe.log"

COLLECTOR_PID=""
APP_PROBE_PID=""
CHAOS_ACTIVE=0
COMPLETED=0

record_event() {
    printf '%s,%s,%s\n' \
      "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
      "$1" "$2" >> "$EVENTS"
}

ready_endpoints() {
    local service="$1"

    kubectl get endpointslices -n default \
      -l "kubernetes.io/service-name=${service}" \
      -o jsonpath='{range .items[*].endpoints[*]}{.conditions.ready}{"\n"}{end}' \
      | awk '$0=="true"{n++} END{print n+0}'
}

workload_healthy() {
    local workload="$1"
    local desired ready endpoints

    desired="$(kubectl get deployment "$workload" -n default \
      -o jsonpath='{.spec.replicas}')"

    ready="$(kubectl get deployment "$workload" -n default \
      -o jsonpath='{.status.readyReplicas}')"
    ready="${ready:-0}"

    endpoints="$(ready_endpoints "$workload")"

    printf '%s: desired=%s ready=%s endpoints=%s\n' \
      "$workload" "$desired" "$ready" "$endpoints"

    [[ "$desired" == "1" && "$ready" == "1" && "$endpoints" -ge 1 ]]
}

assert_workloads_healthy() {
    workload_healthy frontend && workload_healthy cartservice
}

remove_networkchaos() {
    local reason="$1"

    kubectl delete networkchaos "$NAME" \
      -n chaos-mesh --ignore-not-found \
      --wait=true --timeout=120s || return 1

    CHAOS_ACTIVE=0
    record_event networkchaos_resource_deleted "$reason"
}

cleanup() {
    local rc=$?
    trap - EXIT INT TERM
    set +e

    if [[ "$CHAOS_ACTIVE" == "1" ]]; then
        echo "Emergency cleanup: removing NetworkChaos."

        kubectl delete networkchaos "$NAME" \
          -n chaos-mesh --ignore-not-found \
          --wait=true --timeout=120s

        if [[ -f "$EVENTS" ]]; then
            record_event networkchaos_resource_deleted emergency_cleanup
        fi
        CHAOS_ACTIVE=0
    fi

    if [[ -n "$COLLECTOR_PID" ]] &&
       kill -0 "$COLLECTOR_PID" 2>/dev/null; then
        echo "Stopping incomplete collector..."
        kill "$COLLECTOR_PID"
        wait "$COLLECTOR_PID"
    fi

    if [[ -n "$APP_PROBE_PID" ]]; then
        if kill -0 "$APP_PROBE_PID" 2>/dev/null; then
            echo "Stopping incomplete application probe..."
            kill "$APP_PROBE_PID"
        fi
        wait "$APP_PROBE_PID" 2>/dev/null || true
    fi

    if [[ "$rc" -ne 0 ]]; then
        echo "Experiment exited with status $rc."
        echo "Inspect: $LOG"
    fi

    exit "$rc"
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

mkdir -p "$RAW"

echo "=== PREFLIGHT ==="

[[ -f "$COLLECTOR" ]] || {
    echo "ERROR: Collector not found."
    exit 1
}

curl -fsS "${PROMETHEUS_URL}/-/ready" >/dev/null || {
    echo "ERROR: Prometheus is not reachable."
    exit 1
}

APP_BASELINE_STATUS="$(
    curl --silent --show-error --max-time 5       --output /dev/null --write-out '%{http_code}'       "$APP_PROBE_URL"
)" || {
    echo "ERROR: Frontend port-forward is unavailable."
    exit 1
}

[[ "$APP_BASELINE_STATUS" == "200" ]] || {
    echo "ERROR: GET /cart returned HTTP ${APP_BASELINE_STATUS}."
    exit 1
}

for file in "$EVENTS" "$CSV" "$METADATA" "$LOG" \
            "$MANIFEST" "$INJECTED" "$STATUS" \
            "$APP_PROBE_CSV" "$APP_PROBE_LOG"; do
    [[ ! -e "$file" ]] || {
        echo "ERROR: Output already exists: $file"
        exit 1
    }
done

kubectl rollout status deployment/frontend \
  -n default --timeout=60s

kubectl rollout status deployment/cartservice \
  -n default --timeout=60s

assert_workloads_healthy || {
    echo "ERROR: Frontend or CartService is unhealthy."
    exit 1
}

loadgen="$(kubectl get deployment loadgenerator -n default \
  -o jsonpath='{.status.readyReplicas}')"
loadgen="${loadgen:-0}"

[[ "$loadgen" -ge 1 ]] || {
    echo "ERROR: LoadGenerator is not ready."
    exit 1
}

active_network="$(kubectl get networkchaos -A -o name 2>/dev/null || true)"
active_stress="$(kubectl get stresschaos -A -o name 2>/dev/null || true)"

[[ -z "$active_network" && -z "$active_stress" ]] || {
    echo "ERROR: Another NetworkChaos or StressChaos resource exists."
    printf '%s\n%s\n' "$active_network" "$active_stress"
    exit 1
}

minikube ssh -- 'test -d /sys/module/sch_netem' || {
    echo "ERROR: NETEM is unavailable in Minikube."
    exit 1
}

DAEMON_POD="$(
    kubectl get pods -n chaos-mesh -o name |
    grep 'chaos-daemon' | head -n 1 | cut -d/ -f2 || true
)"

[[ -n "$DAEMON_POD" ]] || {
    echo "ERROR: Chaos Daemon pod not found."
    exit 1
}

kubectl exec -n chaos-mesh "$DAEMON_POD" -- sh -c \
  'test -d /sys/module/sch_netem && tc -V >/dev/null' || {
    echo "ERROR: NETEM or tc unavailable in Chaos Daemon."
    exit 1
}

echo "Frontend and CartService are healthy."
echo "NETEM is available."
echo "No conflicting chaos experiments found."

cat > "$MANIFEST" <<EOF_MANIFEST
apiVersion: chaos-mesh.org/v1alpha1
kind: NetworkChaos
metadata:
  name: ${NAME}
  namespace: chaos-mesh
spec:
  action: delay
  mode: one
  selector:
    namespaces:
      - default
    labelSelectors:
      app: cartservice
  target:
    mode: one
    selector:
      namespaces:
        - default
      labelSelectors:
        app: frontend
  direction: to
  delay:
    latency: "100ms"
    jitter: "10ms"
  duration: "180s"
EOF_MANIFEST

kubectl apply --dry-run=server -f "$MANIFEST" >/dev/null

printf 'timestamp_utc,event,details\n' > "$EVENTS"
record_event experiment_started network_delay_100ms_jitter_10ms_180s

echo
echo "Experiment: $EXP_ID"
echo "Collection: 15 minutes"
echo "Healthy baseline: 6 minutes"
echo "Network delay: 100ms +/- 10ms / 180 seconds"
echo "Direction: cartservice to frontend"

echo
echo "=== STARTING TELEMETRY COLLECTION ==="

python -u "$COLLECTOR" \
  --prometheus-url "$PROMETHEUS_URL" \
  --duration-minutes 15 \
  --interval-seconds 30 \
  --experiment-id "$EXP_ID" \
  --phase controlled_network_delay_100ms \
  --scenario "Service failure" \
  --output-dir "$RAW" > "$LOG" 2>&1 &

COLLECTOR_PID=$!

echo
echo "=== STARTING APPLICATION HTTP PROBE ==="

python -u ai/data_collection/experiments/probe_frontend_cartservice.py \
  --url "$APP_PROBE_URL" \
  --output "$APP_PROBE_CSV" \
  --samples 181 \
  --interval-seconds 5 \
  --timeout-seconds 5 \
  > "$APP_PROBE_LOG" 2>&1 &

APP_PROBE_PID=$!
record_event application_probe_started "GET_cart_every_5_seconds"

echo "Application probe PID: $APP_PROBE_PID"

echo
echo "=== HEALTHY BASELINE: 6 MINUTES ==="

for i in $(seq 1 36); do
    kill -0 "$COLLECTOR_PID" 2>/dev/null || {
        echo "ERROR: Collector stopped during baseline."
        exit 1
    }

    kill -0 "$APP_PROBE_PID" 2>/dev/null || {
        echo "ERROR: Application probe stopped during baseline."
        exit 1
    }

    assert_workloads_healthy || {
        echo "ERROR: Workload health changed during baseline."
        exit 1
    }

    sleep 10
done

echo
echo "=== APPLYING NETWORK DELAY ==="

assert_workloads_healthy || {
    echo "ERROR: Workload unhealthy immediately before injection."
    exit 1
}

record_event fault_injection_requested \
  network_delay_100ms_180s

CHAOS_ACTIVE=1
kubectl apply -f "$MANIFEST"

echo "Waiting for NetworkChaos injection confirmation..."

injected="False"

for i in $(seq 1 60); do
    injected="$(kubectl get networkchaos "$NAME" \
      -n chaos-mesh \
      -o jsonpath='{.status.conditions[?(@.type=="AllInjected")].status}' \
      2>/dev/null || true)"

    [[ "$injected" == "True" ]] && break

    kill -0 "$COLLECTOR_PID" 2>/dev/null || {
        echo "ERROR: Collector stopped during injection."
        exit 1
    }

    sleep 1
done

[[ "$injected" == "True" ]] || {
    echo "ERROR: NetworkChaos injection was not confirmed."
    kubectl describe networkchaos "$NAME" -n chaos-mesh
    exit 1
}

record_event fault_injection_confirmed cartservice_to_frontend

kubectl get networkchaos "$NAME" -n chaos-mesh -o yaml > "$INJECTED"

echo "Network delay injection confirmed."

echo
echo "=== MONITORING WORKLOAD HEALTH AND NETWORKCHAOS ==="

recovered=0
degraded=0
deadline=$((SECONDS + 240))

while (( SECONDS < deadline )); do
    kill -0 "$COLLECTOR_PID" 2>/dev/null || {
        echo "ERROR: Collector stopped unexpectedly."
        exit 1
    }

    kill -0 "$APP_PROBE_PID" 2>/dev/null || {
        echo "ERROR: Application probe stopped during NetworkChaos."
        exit 1
    }

    if ! assert_workloads_healthy; then
        echo "WORKLOAD HEALTH DEGRADATION DETECTED."

        record_event service_degradation_observed \
          frontend_or_cartservice_readiness_or_endpoint_loss

        record_event recovery_requested \
          network_delay_safety_stop

        kubectl get networkchaos "$NAME" -n chaos-mesh \
          -o yaml > "$STATUS" 2>/dev/null || true

        remove_networkchaos safety_stop_after_health_degradation || {
            echo "ERROR: Could not confirm NetworkChaos deletion."
            exit 1
        }

        degraded=1
        break
    fi

    recovered="$(kubectl get networkchaos "$NAME" \
      -n chaos-mesh \
      -o jsonpath='{.status.conditions[?(@.type=="AllRecovered")].status}' \
      2>/dev/null || true)"

    # AllRecovered is checked only after AllInjected was observed.
    if [[ "$recovered" == "True" ]]; then
        recovered=1
        break
    fi

    sleep 2
done

FAULT_RECOVERY_CONFIRMED=0

if [[ "$degraded" == "1" ]]; then
    FAULT_RECOVERY_CONFIRMED=1

elif [[ "$recovered" == "1" ]]; then
    kubectl get networkchaos "$NAME" -n chaos-mesh \
      -o yaml > "$STATUS"

    record_event recovery_requested network_delay_duration_elapsed

    remove_networkchaos automatic_duration_recovery || {
        echo "ERROR: NetworkChaos resource cleanup failed."
        exit 1
    }

    FAULT_RECOVERY_CONFIRMED=1

else
    record_event networkchaos_recovery_timeout \
      all_recovered_not_confirmed_within_240_seconds

    kubectl describe networkchaos "$NAME" -n chaos-mesh || true

    remove_networkchaos recovery_timeout_cleanup || {
        echo "ERROR: Could not remove NetworkChaos after timeout."
        exit 1
    }
fi

echo
echo "=== VERIFYING APPLICATION RECOVERY ==="

WORKLOAD_AVAILABILITY_VERIFIED=0

for i in $(seq 1 90); do
    if kubectl rollout status deployment/frontend \
         -n default --timeout=5s >/dev/null 2>&1 &&
       kubectl rollout status deployment/cartservice \
         -n default --timeout=5s >/dev/null 2>&1 &&
       assert_workloads_healthy; then

        WORKLOAD_AVAILABILITY_VERIFIED=1
        break
    fi

    sleep 2
done

if [[ "$WORKLOAD_AVAILABILITY_VERIFIED" == "1" ]]; then
    record_event workload_availability_verified \
      frontend_and_cartservice_ready_with_endpoints
else
    record_event workload_availability_not_verified \
      frontend_or_cartservice_not_healthy
fi

echo
echo "=== VERIFYING APPLICATION RECOVERY ==="

APP_RECOVERY_VERIFIED=0
CONSECUTIVE_HTTP_200=0

if [[ "$WORKLOAD_AVAILABILITY_VERIFIED" == "1" ]]; then
    record_event application_recovery_check_started \
      GET_cart_five_consecutive_HTTP_200

    for i in $(seq 1 5); do
        status="$(
            curl --silent --show-error               --connect-timeout 2               --max-time 5               --output /dev/null               --write-out '%{http_code}'               "$APP_PROBE_URL"
        )" || status="000"

        echo "Recovery request $i/5: HTTP $status"

        if [[ "$status" == "200" ]]; then
            ((CONSECUTIVE_HTTP_200 += 1))
        else
            CONSECUTIVE_HTTP_200=0
            break
        fi

        if [[ "$i" -lt 5 ]]; then
            sleep 1
        fi
    done

    if [[ "$CONSECUTIVE_HTTP_200" == "5" ]]; then
        APP_RECOVERY_VERIFIED=1
        record_event application_recovery_verified \
          five_consecutive_HTTP_200_responses
    else
        record_event application_recovery_not_verified \
          "successful_requests_${CONSECUTIVE_HTTP_200}_of_5"
    fi
else
    record_event application_recovery_not_verified \
      workload_availability_not_verified
fi

echo
echo "=== WAITING FOR COLLECTION TO FINISH ==="

wait "$COLLECTOR_PID"
COLLECTOR_PID=""

echo "Waiting for application HTTP probe..."
wait "$APP_PROBE_PID"
APP_PROBE_PID=""

record_event application_probe_completed "181_http_samples"

python - "$APP_PROBE_CSV" <<'PY'
import csv
import sys
from pathlib import Path
from collections import Counter

path = Path(sys.argv[1])

if not path.is_file():
    raise SystemExit(f"ERROR: Application probe CSV missing: {path}")

with path.open(newline="") as stream:
    reader = csv.DictReader(stream)
    rows = list(reader)

required = {
    "timestamp_utc",
    "http_status",
    "duration_seconds",
    "transport_error",
}

if not required.issubset(reader.fieldnames or []):
    raise SystemExit("ERROR: Application probe CSV has missing columns.")

if len(rows) != 181:
    raise SystemExit(
        f"ERROR: Expected 181 HTTP samples, found {len(rows)}"
    )

statuses = Counter(row["http_status"] for row in rows)
failures = sum(
    row["http_status"] != "200" or bool(row["transport_error"])
    for row in rows
)

print("APPLICATION PROBE VALIDATION PASSED")
print(f"Requests: {len(rows)}")
print(f"HTTP distribution: {dict(statuses)}")
print(f"Non-200 or transport-error samples: {failures}")

PY

python - "$CSV" <<'PY'
import csv
import sys
from pathlib import Path

path = Path(sys.argv[1])

if not path.is_file():
    raise SystemExit(f"ERROR: Collector CSV missing: {path}")

with path.open(newline="") as stream:
    rows = list(csv.DictReader(stream))

if len(rows) != 31:
    raise SystemExit(f"ERROR: Expected 31 observations, found {len(rows)}")

for index, row in enumerate(rows, 1):
    for field in ("kube_state_metrics_up", "cadvisor_up"):
        if float(row[field]) != 1:
            raise SystemExit(
                f"ERROR: {field} unavailable at observation {index}"
            )

print("TELEMETRY VALIDATION PASSED")
print(f"Observations: {len(rows)}")
print("Monitoring targets: healthy throughout collection")
PY

if [[ "$FAULT_RECOVERY_CONFIRMED" != "1" ||
      "$WORKLOAD_AVAILABILITY_VERIFIED" != "1" ||
      "$APP_RECOVERY_VERIFIED" != "1" ]]; then
    record_event experiment_completed \
      telemetry_collected_workload_availability_not_verified
    echo "ERROR: Experiment data collected, but recovery was not fully verified."
    exit 1
fi

if [[ "$degraded" == "1" ]]; then
    record_event experiment_completed \
      network_delay_safety_stopped_after_degradation
    echo "=== EXPERIMENT COMPLETED: SAFETY STOP ==="
else
    record_event experiment_completed \
      network_delay_100ms_180s_completed
    echo "=== EXPERIMENT COMPLETED: FULL NETWORK DELAY ==="
fi

COMPLETED=1

echo
cat "$EVENTS"

echo
echo "Collector log: $LOG"
echo "Experiment ID: $EXP_ID"
echo "NetworkChaos manifest: $MANIFEST"
