
#!/usr/bin/env python3
"""Backfill historical CPU throttling into a separate six-feature CSV."""

import argparse
import csv
import json
import math
import sys

from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen


THROTTLING_QUERY = """
100 *
sum(rate(container_cpu_cfs_throttled_periods_total{
    namespace="default",
    pod=~"cartservice-.*"
}[1m]))
/
clamp_min(
    sum(rate(container_cpu_cfs_periods_total{
        namespace="default",
        pod=~"cartservice-.*"
    }[1m])),
    1e-12
)
"""

PERIODS_QUERY = """
sum(rate(container_cpu_cfs_periods_total{
    namespace="default",
    pod=~"cartservice-.*"
}[1m]))
"""

NEW_FEATURE = "cpu_throttling_percentage"


def prometheus_query(base_url, query, timestamp, timeout):
    params = urlencode({
        "query": query,
        "time": timestamp,
    })

    url = base_url.rstrip("/") + "/api/v1/query?" + params
    request = Request(url, headers={"Accept": "application/json"})

    try:
        with urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        raise RuntimeError(f"Prometheus request failed: {exc}") from exc

    if payload.get("status") != "success":
        raise RuntimeError(f"Prometheus query failed: {payload}")

    results = payload.get("data", {}).get("result", [])

    if len(results) != 1 or "value" not in results[0]:
        raise RuntimeError(
            f"Expected one historical result at {timestamp}; "
            f"received {len(results)}."
        )

    value = float(results[0]["value"][1])

    if not math.isfinite(value):
        raise RuntimeError(f"Invalid historical value at {timestamp}.")

    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--csv", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument(
        "--prometheus-url",
        default="http://127.0.0.1:9090",
    )
    parser.add_argument(
        "--output-dir",
        default="ai/data_collection/enriched_v1",
    )
    parser.add_argument("--timeout-seconds", type=int, default=15)

    args = parser.parse_args()

    source_csv = Path(args.csv)
    source_metadata = Path(args.metadata)
    output_dir = Path(args.output_dir)

    if not source_csv.is_file() or not source_metadata.is_file():
        raise FileNotFoundError("Input CSV or metadata file not found.")

    metadata = json.loads(source_metadata.read_text())

    with source_csv.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        original_fields = reader.fieldnames or []

    required = {
        "experiment_id",
        "prometheus_eval_unix",
        "ready_pod_count",
        "ready_endpoint_count",
    }

    missing = required - set(original_fields)

    if missing:
        raise ValueError(f"CSV missing fields: {sorted(missing)}")

    if NEW_FEATURE in original_fields:
        raise ValueError("CSV already contains the throttling feature.")

    if not rows:
        raise ValueError("Input CSV is empty.")

    output_rows = []
    no_pod_count = 0

    print(f"Experiment: {metadata['experiment_id']}")
    print(f"Rows to enrich: {len(rows)}")

    for index, row in enumerate(rows, start=1):
        timestamp = row["prometheus_eval_unix"]
        ready_pods = float(row["ready_pod_count"])

        if ready_pods == 0:
            # There was no cartservice pod at this timestamp.
            # No CPU scheduling periods existed to be throttled.
            throttling = 0.0
            no_pod_count += 1
        else:
            periods = prometheus_query(
                args.prometheus_url,
                PERIODS_QUERY,
                timestamp,
                args.timeout_seconds,
            )

            if periods <= 0:
                raise RuntimeError(
                    f"No valid CPU periods at observation {index} "
                    f"({timestamp}). Refusing to invent a zero value."
                )

            throttling = prometheus_query(
                args.prometheus_url,
                THROTTLING_QUERY,
                timestamp,
                args.timeout_seconds,
            )

            if not 0 <= throttling <= 100:
                raise RuntimeError(
                    f"Invalid throttling percentage at row {index}: "
                    f"{throttling}"
                )

        enriched = dict(row)
        enriched[NEW_FEATURE] = f"{throttling:.8f}"
        output_rows.append(enriched)

        print(
            f"[{index}/{len(rows)}] "
            f"{row['scheduled_at_utc']} "
            f"throttling={throttling:.4f}%",
            flush=True,
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    output_csv = output_dir / f"{source_csv.stem}.six_feature.csv"
    output_metadata = (
        output_dir / f"{source_csv.stem}.six_feature.metadata.json"
    )

    if output_csv.exists() or output_metadata.exists():
        raise FileExistsError(
            "Enriched output already exists. "
            "Choose another output directory."
        )

    fields = original_fields + [NEW_FEATURE]

    # Write only new enriched copies. Original files remain untouched.
    with output_csv.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)

    enriched_metadata = dict(metadata)
    enriched_metadata["feature_names"] = [
        "ready_pod_count",
        "ready_endpoint_count",
        "container_restarts_last_5m",
        "cpu_cores",
        "memory_bytes",
        NEW_FEATURE,
    ]

    enriched_metadata["historical_backfill"] = {
        "feature": NEW_FEATURE,
        "method": "Prometheus instant queries at original evaluation timestamps",
        "promql_window_seconds": 60,
        "no_pod_semantics": (
            "Zero assigned because no cartservice pod existed "
            "and therefore no CPU scheduling periods existed."
        ),
        "source_csv": str(source_csv),
        "raw_files_modified": False,
    }

    enriched_metadata["completed_rows"] = len(output_rows)

    with output_metadata.open("x", encoding="utf-8") as file:
        json.dump(enriched_metadata, file, indent=2)
        file.write("\n")

    print("\nBACKFILL COMPLETED")
    print(f"Rows: {len(output_rows)}")
    print(f"Observations without pods: {no_pod_count}")
    print(f"CSV: {output_csv}")
    print(f"Metadata: {output_metadata}")
    print("Original files were not modified.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"BACKFILL FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
