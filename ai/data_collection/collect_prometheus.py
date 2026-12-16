#!/usr/bin/env python3
"""Collect raw Service failure telemetry for Verified Recovery.

Uses only the Python standard library.

All signals are queried at one common Prometheus evaluation timestamp.
Raw observations are saved without assigning HEALTHY or FAILED labels.
"""

import argparse
import csv
import json
import math
import os
import sys
import time

from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


QUERIES = {
    # Monitoring health checks
    "kube_state_metrics_up": ('min(up{job="kube-state-metrics"}) or vector(0)'),
    "cadvisor_up": (
        'min(up{job="kubelet", metrics_path="/metrics/cadvisor"}) or vector(0)'
    ),
    # Kubernetes service availability
    "ready_pod_count": (
        'sum(kube_pod_status_ready{namespace="default", '
        'pod=~"cartservice-.*", condition="true"}) or vector(0)'
    ),
    "ready_endpoint_count": (
        'sum(kube_endpointslice_endpoints{namespace="default", '
        'targetref_kind="Pod", targetref_name=~"cartservice-.*", '
        'ready="true", terminating="false"}) or vector(0)'
    ),
    "container_restarts_last_5m": (
        "sum(increase(kube_pod_container_status_restarts_total{"
        'namespace="default", pod=~"cartservice-.*", '
        'container="server"}[5m])) or vector(0)'
    ),
    # Resource usage
    "cpu_cores": (
        "sum(node_namespace_pod_container:"
        "container_cpu_usage_seconds_total:sum_rate5m{"
        'namespace="default", pod=~"cartservice-.*", '
        'container="pod"}) or vector(0)'
    ),
    "memory_bytes": (
        "sum(node_namespace_pod_container:"
        "container_memory_working_set_bytes{"
        'namespace="default", pod=~"cartservice-.*", '
        'container="pod"}) or vector(0)'
    ),
    # NEW: CPU throttling percentage
    "cpu_throttling_percentage": (
        "(100 * "
        "sum(rate(container_cpu_cfs_throttled_periods_total{"
        'namespace="default", pod=~"cartservice-.*"}[1m])) '
        "/ clamp_min("
        "sum(rate(container_cpu_cfs_periods_total{"
        'namespace="default", pod=~"cartservice-.*"}[1m])), '
        "1e-12)) or vector(0)"
    ),
}


FEATURE_NAMES = [
    "ready_pod_count",
    "ready_endpoint_count",
    "container_restarts_last_5m",
    "cpu_cores",
    "memory_bytes",
    "cpu_throttling_percentage",
]


CSV_FIELDS = [
    "experiment_id",
    "scenario",
    "phase",
    "poll_index",
    "scheduled_at_utc",
    "observed_at_utc",
    "prometheus_eval_unix",
    "kube_state_metrics_up",
    "cadvisor_up",
    "ready_pod_count",
    "ready_endpoint_count",
    "container_restarts_last_5m",
    "cpu_cores",
    "memory_bytes",
    "cpu_throttling_percentage",
]


def utc_iso(unix_time):
    return (
        datetime.fromtimestamp(unix_time, timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def query_prometheus(base_url, promql, eval_time, timeout):
    params = urlencode(
        {
            "query": promql,
            "time": f"{eval_time:.6f}",
        }
    )

    url = base_url.rstrip("/") + "/api/v1/query?" + params

    request = Request(
        url,
        headers={"Accept": "application/json"},
    )

    try:
        with urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))

    except (
        HTTPError,
        URLError,
        TimeoutError,
        OSError,
        json.JSONDecodeError,
    ) as exc:
        raise RuntimeError(f"Prometheus request failed: {exc}") from exc

    if payload.get("status") != "success":
        raise RuntimeError(f"Prometheus query failed: {payload}")

    results = payload.get("data", {}).get("result", [])

    if len(results) != 1 or "value" not in results[0]:
        raise RuntimeError(
            "Expected exactly one instant-vector result, "
            f"got {len(results)} for query: {promql}"
        )

    value = float(results[0]["value"][1])

    if not math.isfinite(value):
        raise RuntimeError(f"Non-finite result for query: {promql}")

    return value


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--prometheus-url",
        default=os.environ.get(
            "PROMETHEUS_URL",
            "http://127.0.0.1:9090",
        ),
        help="Prometheus base URL",
    )

    parser.add_argument(
        "--duration-minutes",
        type=float,
        default=30,
        help="Collection duration in minutes",
    )

    parser.add_argument(
        "--experiment-id",
        default=None,
        help="Unique experiment identifier",
    )

    parser.add_argument(
        "--phase",
        default="normal_operation_pilot",
        help="Experiment phase",
    )

    parser.add_argument(
        "--scenario",
        default="Service failure",
        help="Failure scenario name",
    )

    parser.add_argument(
        "--interval-seconds",
        type=int,
        default=30,
        help="Sampling interval",
    )

    parser.add_argument(
        "--output-dir",
        default="ai/data_collection/raw",
        help="Output directory",
    )

    parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=10,
        help="Prometheus request timeout",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if args.interval_seconds <= 0 or args.duration_minutes <= 0:
        print(
            "ERROR: Duration and interval must be positive.",
            file=sys.stderr,
        )
        return 2

    duration_seconds = round(args.duration_minutes * 60)

    if duration_seconds % args.interval_seconds != 0:
        print(
            "ERROR: Duration must be an exact multiple of the sampling interval.",
            file=sys.stderr,
        )
        return 2

    sample_count = (duration_seconds // args.interval_seconds) + 1

    start_wall = time.time()
    start_mono = time.monotonic()

    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    phase_slug = "-".join(
        part for part in args.phase.lower().replace("/", "-").split() if part
    )

    experiment_id = args.experiment_id or f"sf-{phase_slug}-{run_stamp}"

    allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"

    if not experiment_id or any(char not in allowed for char in experiment_id):
        print(
            "ERROR: Invalid experiment ID.",
            file=sys.stderr,
        )
        return 2

    if not args.phase.strip() or not args.scenario.strip():
        print(
            "ERROR: Phase and scenario must be non-empty.",
            file=sys.stderr,
        )
        return 2

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / f"{experiment_id}.csv"
    metadata_path = output_dir / f"{experiment_id}.metadata.json"

    metadata = {
        "experiment_id": experiment_id,
        "scenario": args.scenario,
        "phase": args.phase,
        "service": "cartservice",
        "namespace": "default",
        "workload": {
            "target": "frontend:80",
            "virtual_users": 10,
            "spawn_rate_users_per_second": 1,
        },
        "feature_names": FEATURE_NAMES,
        "monitoring_health_fields": [
            "kube_state_metrics_up",
            "cadvisor_up",
        ],
        "sampling_interval_seconds": args.interval_seconds,
        "input_window_seconds": 300,
        "prediction_horizon_seconds": 60,
        "prometheus_url": args.prometheus_url.rstrip("/"),
        "started_at_utc": utc_iso(start_wall),
        "planned_duration_seconds": duration_seconds,
        "planned_samples_including_start_and_end": sample_count,
        "promql": QUERIES,
        "ground_truth_labels_added": False,
        "note": (
            "Raw observations only. "
            "CPU throttling percentage is calculated using "
            "one-minute rates. "
            "Do not treat this pilot as the complete training dataset."
        ),
    }

    try:
        # Exclusive file creation prevents accidental overwriting.
        with csv_path.open(
            "x",
            newline="",
            encoding="utf-8",
        ) as csv_file:
            with metadata_path.open(
                "x",
                encoding="utf-8",
            ) as metadata_file:
                json.dump(metadata, metadata_file, indent=2)
                metadata_file.write("\n")

            writer = csv.DictWriter(
                csv_file,
                fieldnames=CSV_FIELDS,
            )

            writer.writeheader()
            csv_file.flush()

            print(
                f"Experiment: {experiment_id}",
                flush=True,
            )

            print(
                f"Prometheus: {args.prometheus_url}",
                flush=True,
            )

            print(
                f"Sampling: every {args.interval_seconds}s "
                f"for {args.duration_minutes:g} minutes",
                flush=True,
            )

            print(
                f"Expected rows: {sample_count}",
                flush=True,
            )

            print(
                "Features: 6 telemetry signals",
                flush=True,
            )

            print(
                "Collecting raw observations; no HEALTHY/FAILED labels assigned.",
                flush=True,
            )

            for index in range(sample_count):
                target_mono = start_mono + index * args.interval_seconds

                wait_seconds = target_mono - time.monotonic()

                if wait_seconds > 0:
                    time.sleep(wait_seconds)

                # One shared Prometheus evaluation timestamp.
                eval_time = time.time()

                values = {
                    name: query_prometheus(
                        args.prometheus_url,
                        promql,
                        eval_time,
                        args.timeout_seconds,
                    )
                    for name, promql in QUERIES.items()
                }

                # Monitoring health checks.
                if values["kube_state_metrics_up"] != 1:
                    raise RuntimeError("kube-state-metrics target is not UP.")

                if values["cadvisor_up"] != 1:
                    raise RuntimeError("Kubelet cAdvisor target is not UP.")

                # Sanity-check the new metric.
                throttling = values["cpu_throttling_percentage"]

                if not 0 <= throttling <= 100:
                    raise RuntimeError(
                        f"CPU throttling percentage outside valid range: {throttling}"
                    )

                scheduled_time = start_wall + index * args.interval_seconds

                row = {
                    "experiment_id": experiment_id,
                    "scenario": args.scenario,
                    "phase": args.phase,
                    "poll_index": index + 1,
                    "scheduled_at_utc": utc_iso(scheduled_time),
                    "observed_at_utc": utc_iso(eval_time),
                    "prometheus_eval_unix": f"{eval_time:.6f}",
                    **values,
                }

                writer.writerow(row)
                csv_file.flush()

                print(
                    f"[{index + 1}/{sample_count}] "
                    f"{utc_iso(eval_time)} "
                    f"ready_pods={values['ready_pod_count']:g} "
                    f"ready_endpoints={values['ready_endpoint_count']:g} "
                    f"restarts_5m={values['container_restarts_last_5m']:.3f} "
                    f"cpu={values['cpu_cores']:.6f} cores "
                    f"memory={values['memory_bytes']:.0f} bytes "
                    f"throttling={throttling:.3f}%",
                    flush=True,
                )

                if (
                    index < sample_count - 1
                    and time.monotonic() > target_mono + args.interval_seconds
                ):
                    raise RuntimeError(
                        "A poll took longer than the sampling interval. "
                        "Stopping rather than silently creating "
                        "irregular samples."
                    )

    except KeyboardInterrupt:
        print(
            f"\nInterrupted. Partial CSV retained at: {csv_path}",
            file=sys.stderr,
        )
        return 130

    except Exception as exc:
        print(
            f"\nERROR: {exc}",
            file=sys.stderr,
        )

        print(
            f"Partial CSV (if created): {csv_path}",
            file=sys.stderr,
        )

        print(
            f"Metadata (if created): {metadata_path}",
            file=sys.stderr,
        )

        return 1

    metadata["collection_status"] = "completed"
    metadata["completed_at_utc"] = utc_iso(time.time())
    metadata["completed_rows"] = sample_count

    metadata_path.write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\nCollection completed.", flush=True)
    print(f"CSV:      {csv_path}", flush=True)
    print(f"Metadata: {metadata_path}", flush=True)
    print(f"Rows:     {sample_count}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
