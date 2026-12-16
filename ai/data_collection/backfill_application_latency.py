#!/usr/bin/env python3
"""Backfill CartService client-operation p95 latency into a separate CSV."""

import argparse
import csv
import json
import math
import sys

from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen


BASE_FEATURES = [
    "ready_pod_count",
    "ready_endpoint_count",
    "container_restarts_last_5m",
    "cpu_cores",
    "memory_bytes",
    "cpu_throttling_percentage",
]

NEW_FEATURES = {
    "cartservice_additem_p95_ms": "hipstershop.CartService/AddItem",
    "cartservice_getcart_p95_ms": "hipstershop.CartService/GetCart",
}

LATENCY_QUERIES = {
    feature: f"""
        histogram_quantile(
            0.95,
            sum by (le) (
                rate(traces_span_metrics_duration_milliseconds_bucket{{
                    service_name="frontend",
                    span_kind="SPAN_KIND_CLIENT",
                    span_name="{span_name}"
                }}[1m])
            )
        )
    """
    for feature, span_name in NEW_FEATURES.items()
}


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
        raise RuntimeError(
            f"Prometheus request failed at {timestamp}: {exc}"
        ) from exc

    if payload.get("status") != "success":
        raise RuntimeError(
            f"Prometheus query failed at {timestamp}: {payload}"
        )

    results = payload.get("data", {}).get("result", [])

    if len(results) != 1 or "value" not in results[0]:
        raise RuntimeError(
            f"Expected exactly one latency result at {timestamp}; "
            f"received {len(results)}. "
            "Missing latency data will not be replaced with zero."
        )

    try:
        value = float(results[0]["value"][1])
    except (TypeError, ValueError, IndexError) as exc:
        raise RuntimeError(
            f"Invalid latency result at {timestamp}: {results}"
        ) from exc

    if not math.isfinite(value) or value < 0:
        raise RuntimeError(
            f"Invalid p95 latency at {timestamp}: {value}"
        )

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
        default="ai/data_collection/enriched_application_v1",
    )
    parser.add_argument("--timeout-seconds", type=int, default=15)

    args = parser.parse_args()

    source_csv = Path(args.csv)
    source_metadata = Path(args.metadata)
    output_dir = Path(args.output_dir)

    if not source_csv.is_file() or not source_metadata.is_file():
        raise FileNotFoundError("Input CSV or metadata file not found.")

    if args.timeout_seconds <= 0:
        raise ValueError("Timeout must be positive.")

    metadata = json.loads(source_metadata.read_text(encoding="utf-8"))

    with source_csv.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        original_fields = reader.fieldnames or []

    required_fields = {
        "experiment_id",
        "prometheus_eval_unix",
        *BASE_FEATURES,
    }

    missing_fields = required_fields - set(original_fields)

    if missing_fields:
        raise ValueError(
            f"Input CSV missing required fields: {sorted(missing_fields)}"
        )

    already_present = set(NEW_FEATURES) & set(original_fields)

    if already_present:
        raise ValueError(
            f"Input already contains application latency features: "
            f"{sorted(already_present)}"
        )

    if not rows:
        raise ValueError("Input CSV is empty.")

    experiment_id = metadata.get("experiment_id")

    if not experiment_id:
        raise ValueError("Metadata does not contain experiment_id.")

    if any(row["experiment_id"] != experiment_id for row in rows):
        raise ValueError("CSV contains inconsistent experiment IDs.")

    print(f"Experiment: {experiment_id}")
    print(f"Rows to enrich: {len(rows)}")
    print("Features:", ", ".join(NEW_FEATURES))

    output_rows = []

    for index, row in enumerate(rows, start=1):
        timestamp = row["prometheus_eval_unix"]

        try:
            numeric_timestamp = float(timestamp)
        except ValueError as exc:
            raise RuntimeError(
                f"Invalid Prometheus timestamp at row {index}: {timestamp}"
            ) from exc

        if not math.isfinite(numeric_timestamp):
            raise RuntimeError(
                f"Non-finite Prometheus timestamp at row {index}."
            )

        enriched = dict(row)
        values = {}

        for feature, query in LATENCY_QUERIES.items():
            value = prometheus_query(
                args.prometheus_url,
                query,
                timestamp,
                args.timeout_seconds,
            )

            values[feature] = value
            enriched[feature] = f"{value:.8f}"

        output_rows.append(enriched)

        print(
            f"[{index}/{len(rows)}] "
            f"{row.get('observed_at_utc', timestamp)} "
            f"AddItem={values['cartservice_additem_p95_ms']:.3f} ms "
            f"GetCart={values['cartservice_getcart_p95_ms']:.3f} ms",
            flush=True,
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    output_stem = source_csv.stem

    if output_stem.endswith(".six_feature"):
        output_stem = output_stem.removesuffix(".six_feature")

    output_csv = output_dir / f"{output_stem}.eight_feature.csv"
    output_metadata = (
        output_dir / f"{output_stem}.eight_feature.metadata.json"
    )

    if output_csv.exists() or output_metadata.exists():
        raise FileExistsError(
            "Enriched output already exists. "
            "Choose another output directory rather than overwriting it."
        )

    fields = original_fields + list(NEW_FEATURES)

    enriched_metadata = dict(metadata)
    enriched_metadata["source_feature_names"] = metadata.get(
        "feature_names", BASE_FEATURES
    )
    enriched_metadata["feature_names"] = BASE_FEATURES + list(NEW_FEATURES)

    enriched_metadata["application_latency_backfill"] = {
        "features": {
            feature: {
                "span_name": span_name,
                "statistic": "p95",
                "unit": "milliseconds",
            }
            for feature, span_name in NEW_FEATURES.items()
        },
        "method": (
            "Prometheus instant queries at the original "
            "prometheus_eval_unix timestamps."
        ),
        "promql_rate_window_seconds": 60,
        "histogram_quantile": 0.95,
        "source_csv": str(source_csv),
        "raw_files_modified": False,
        "missing_value_policy": (
            "Fail if a query returns no unique finite result. "
            "Missing latency is never converted to zero."
        ),
    }

    enriched_metadata["completed_rows"] = len(output_rows)

    # Write only new enriched copies. Never modify the source files.
    with output_csv.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)

    with output_metadata.open("x", encoding="utf-8") as file:
        json.dump(enriched_metadata, file, indent=2)
        file.write("\n")

    print("\nAPPLICATION LATENCY BACKFILL COMPLETED")
    print(f"Rows: {len(output_rows)}")
    print(f"Features added: {len(NEW_FEATURES)}")
    print(f"CSV: {output_csv}")
    print(f"Metadata: {output_metadata}")
    print("Original files were not modified.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"BACKFILL FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
