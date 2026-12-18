
#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"

NAME="cartservice-cpu-stress-35-300s"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
EXP_ID="sf-cartservice-cpu-stress-35-300s-${STAMP}"

RAW="ai/data_collection/raw"
MANIFEST="ai/data_collection/experiments/${NAME}.yaml"
EVENTS="${RAW}/${EXP_ID}.events.csv"
LOG="${RAW}/${EXP_ID}.collector.log"

mkdir -p "$RAW"

COLLECTOR_PID=""
STRESS_ACTIVE=0

record_event() {
    printf '%s,%s,%s\n' \
      "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
      "$1" "$2" >> "$EVENTS"
}

ready_endpoints() {
    kubectl get endpointslices -n default \
      -l kubernetes.io/service-name=cartservice \
      -o jsonpath='{range .items[*].endpoints[*]}{.conditions.ready}{"\n"}{end}' \
      | awk '$0=="true"{n++} END{print n+0}'
}

cleanup() {
    local rc=$?
    trap - EXIT INT TERM
    set +e

    if [[ "$STRESS_ACTIVE" == "1" ]]; then
        echo "Emergency cleanup: removing CPU stress..."
        kubectl delete stresschaos "$NAME" \
          -n chaos-mesh --ignore-not-found \
          --wait=true --timeout=90s

        if [[ -f "$EVENTS" ]]; then
            record_event stress_resource_deleted automatic_cleanup
        fi
    fi

    if [[ -n "$COLLECTOR_PID" ]] &&
       kill -0 "$COLLECTOR_PID" 2>/dev/null; then
        echo "Stopping incomplete collector..."
        kill "$COLLECTOR_PID"
        wait "$COLLECTOR_PID"
    fi

    if [[ "$rc" -ne 0 ]]; then
        echo "Experiment exited with status $rc."
        echo "Check: $LOG"
    fi

    exit "$rc"
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "=== PREFLIGHT ==="

curl -fsS http://127.0.0.1:9090/-/ready >/dev/null
curl -fsS http://127.0.0.1:8000/health >/dev/null

kubectl rollout status deployment/cartservice \
  -n default --timeout=60s

ready="$(kubectl get deployment cartservice -n default \
  -o jsonpath='{.status.readyReplicas}')"
ready="${ready:-0}"

endpoints="$(ready_endpoints)"

[[ "$ready" == "1" && "$endpoints" -ge 1 ]] || {
    echo "ERROR: Cartservice is not healthy."
    exit 1
}

loadgen="$(kubectl get deployment loadgenerator -n default \
  -o jsonpath='{.status.readyReplicas}')"
loadgen="${loadgen:-0}"

[[ "$loadgen" -ge 1 ]] || {
    echo "ERROR: LoadGenerator is not ready."
    exit 1
}

active="$(kubectl get stresschaos -A -o name)"

[[ -z "$active" ]] || {
    echo "ERROR: Another StressChaos experiment exists."
    exit 1
}

for file in "$EVENTS" \
            "${RAW}/${EXP_ID}.csv" \
            "${RAW}/${EXP_ID}.metadata.json"; do
    [[ ! -e "$file" ]] || {
        echo "ERROR: Output already exists: $file"
        exit 1
    }
done

printf 'timestamp_utc,event,details\n' > "$EVENTS"

cat > "$MANIFEST" <<EOF
apiVersion: chaos-mesh.org/v1alpha1
kind: StressChaos
metadata:
  name: ${NAME}
  namespace: chaos-mesh
spec:
  mode: one
  selector:
    namespaces:
      - default
    labelSelectors:
      app: cartservice
  containerNames:
    - server
  duration: "300s"
  stressors:
    cpu:
      workers: 1
      load: 35
EOF

record_event experiment_started cpu_stress_35pct_300s

echo "Experiment: $EXP_ID"
echo "Collection: 15 minutes"
echo "Stress: 35% CPU / 300 seconds"

echo
echo "=== STARTING TELEMETRY COLLECTION ==="

python -u ai/data_collection/collect_prometheus.py \
  --duration-minutes 15 \
  --interval-seconds 30 \
  --experiment-id "$EXP_ID" \
  --phase controlled_cpu_stress_35pct_300s \
  --scenario "Service failure" \
  --output-dir "$RAW" > "$LOG" 2>&1 &

COLLECTOR_PID=$!

# Wait for initial observation.
started=0

for i in $(seq 1 60); do
    if grep -Fq '[1/31]' "$LOG"; then
        started=1
        break
    fi

    kill -0 "$COLLECTOR_PID" 2>/dev/null || {
        cat "$LOG"
        exit 1
    }

    sleep 1
done

[[ "$started" == "1" ]] || {
    echo "ERROR: Collector failed to start."
    exit 1
}

echo
echo "=== HEALTHY BASELINE: 6 MINUTES ==="

for i in $(seq 1 36); do
    kill -0 "$COLLECTOR_PID" 2>/dev/null || {
        cat "$LOG"
        exit 1
    }
    sleep 10
done

# Check service again before injection.
ready="$(kubectl get deployment cartservice -n default \
  -o jsonpath='{.status.readyReplicas}')"
ready="${ready:-0}"

endpoints="$(ready_endpoints)"

[[ "$ready" == "1" && "$endpoints" -ge 1 ]] || {
    echo "ERROR: Cartservice degraded before injection."
    exit 1
}

echo
echo "=== APPLYING CPU STRESS ==="

record_event fault_injection_requested cpu_stress_35pct_300s

STRESS_ACTIVE=1
kubectl apply -f "$MANIFEST"

# Wait for Chaos Mesh to confirm injection.
injected="False"

for i in $(seq 1 60); do
    injected="$(kubectl get stresschaos "$NAME" \
      -n chaos-mesh \
      -o jsonpath='{.status.conditions[?(@.type=="AllInjected")].status}' \
      2>/dev/null || true)"

    [[ "$injected" == "True" ]] && break
    sleep 1
done

[[ "$injected" == "True" ]] || {
    echo "ERROR: Injection was not confirmed."
    kubectl describe stresschaos "$NAME" -n chaos-mesh
    exit 1
}

record_event stress_injection_confirmed target_server

kubectl get stresschaos "$NAME" -n chaos-mesh -o yaml \
  > "${RAW}/${EXP_ID}.stresschaos-injected.yaml"

echo "CPU stress injection confirmed."

echo
echo "=== MONITORING SERVICE HEALTH ==="

recovered=0
degraded=0
deadline=$((SECONDS + 360))

while (( SECONDS < deadline )); do

    kill -0 "$COLLECTOR_PID" 2>/dev/null || {
        echo "ERROR: Collector stopped unexpectedly."
        exit 1
    }

    ready="$(kubectl get deployment cartservice -n default \
      -o jsonpath='{.status.readyReplicas}')"
    ready="${ready:-0}"

    endpoints="$(ready_endpoints)"

    # Stop stress immediately if service availability drops.
    if [[ "$ready" != "1" || "$endpoints" -lt 1 ]]; then
        echo "SERVICE DEGRADATION DETECTED."

        record_event service_degradation_observed \
          "ready_${ready}_endpoints_${endpoints}"

        record_event stress_early_recovery_requested \
          service_health_safety_stop

        kubectl delete stresschaos "$NAME" \
          -n chaos-mesh --wait=true --timeout=90s

        STRESS_ACTIVE=0

        record_event stress_resource_deleted \
          safety_stop_after_degradation

        degraded=1
        break
    fi

    recovered="$(kubectl get stresschaos "$NAME" \
      -n chaos-mesh \
      -o jsonpath='{.status.conditions[?(@.type=="AllRecovered")].status}' \
      2>/dev/null || true)"

    if [[ "$recovered" == "True" ]]; then
        recovered=1
        break
    fi

    sleep 2
done

if [[ "$degraded" == "0" ]]; then
    [[ "$recovered" == "1" ]] || {
        echo "ERROR: Stress recovery was not confirmed."
        kubectl describe stresschaos "$NAME" -n chaos-mesh
        exit 1
    }

    kubectl get stresschaos "$NAME" -n chaos-mesh -o yaml \
      > "${RAW}/${EXP_ID}.stresschaos-status.yaml"

    record_event stress_duration_elapsed cpu_stress_300s

    kubectl delete stresschaos "$NAME" \
      -n chaos-mesh --wait=true --timeout=90s

    STRESS_ACTIVE=0

    record_event stress_resource_deleted automatic_recovery
fi

echo
echo "=== VERIFYING CARTSERVICE ==="

SERVICE_RECOVERY_VERIFIED=0

if kubectl rollout status deployment/cartservice \
  -n default --timeout=180s; then

    ready="$(kubectl get deployment cartservice -n default \
      -o jsonpath='{.status.readyReplicas}')"
    ready="${ready:-0}"

    endpoints="$(ready_endpoints)"

    if [[ "$ready" == "1" && "$endpoints" -ge 1 ]]; then
        record_event service_recovery_verified \
          one_ready_replica_and_endpoint
        SERVICE_RECOVERY_VERIFIED=1
    else
        record_event service_recovery_not_verified \
          "ready_${ready}_endpoints_${endpoints}"
    fi
else
    record_event service_recovery_not_verified rollout_timeout
    echo "WARNING: Rollout did not complete successfully."
fi

echo
echo "=== WAITING FOR COLLECTION TO FINISH ==="

wait "$COLLECTOR_PID"
COLLECTOR_PID=""

if [[ "$SERVICE_RECOVERY_VERIFIED" != "1" ]]; then
    record_event experiment_completed \
      data_collected_service_recovery_not_verified
    echo "ERROR: Telemetry collected, but service recovery was not verified."
    exit 1
fi

if [[ "$degraded" == "1" ]]; then
    record_event experiment_completed \
      cpu_stress_35pct_300s_safety_stopped_after_degradation
    echo
    echo "=== EXPERIMENT COMPLETED: SAFETY STOP ==="
else
    record_event experiment_completed cpu_stress_35pct_300s_completed
    echo
    echo "=== EXPERIMENT COMPLETED: FULL STRESS DURATION ==="
fi

cat "$EVENTS"

echo
echo "Collector log: $LOG"
echo "Experiment ID: $EXP_ID"
