#!/usr/bin/env python3
"""Prepare datasets with separate availability and performance targets."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import prepare_service_failure_dataset_v3 as v3


# Extend the existing six input features with application latency.
FEATURE_NAMES = list(v3.FEATURE_NAMES) + [
    "cartservice_additem_p95_ms",
    "cartservice_getcart_p95_ms",
]

THRESHOLDS_MS = {
    "cartservice_additem_p95_ms": 7.467,
    "cartservice_getcart_p95_ms": 5.625,
}

PERSISTENCE_OBSERVATIONS = 3

# Make the existing v3 loader and window builder use all eight features.
v3.FEATURE_NAMES = FEATURE_NAMES
v3.REQUIRED_CSV_FIELDS = v3.REQUIRED_CSV_FIELDS | set(FEATURE_NAMES)


def classify_performance(rows, target_index, horizon_interventions,
                         input_end_timestamp):
    """Classify sustained degradation at the future target timestamp."""

    first_index = target_index - PERSISTENCE_OBSERVATIONS + 1
    samples = rows[first_index:target_index + 1]

    if len(samples) != PERSISTENCE_OBSERVATIONS:
        raise ValueError("Insufficient observations for performance labeling.")

    if samples[0]["_timestamp"] != input_end_timestamp:
        raise ValueError(
            "Performance persistence window does not start at input-window end."
        )

    evidence = {
        "persistence_observations": PERSISTENCE_OBSERVATIONS,
        "observation_timestamps_utc": [
            row["scheduled_at_utc"] for row in samples
        ],
        "operations": {},
    }

    degraded_operations = []

    for feature, threshold in THRESHOLDS_MS.items():
        values = [float(row[feature]) for row in samples]
        exceeded = [value > threshold for value in values]
        persistent = all(exceeded)

        evidence["operations"][feature] = {
            "threshold_ms": threshold,
            "p95_values_ms": values,
            "threshold_exceeded": exceeded,
            "persistent_exceedance": persistent,
        }

        if persistent:
            degraded_operations.append(feature)

    evidence["degraded_operations"] = degraded_operations

    if horizon_interventions:
        label = "AMBIGUOUS"
        reason = (
            "An intervention occurred inside the prediction horizon."
        )
    elif degraded_operations:
        label = "DEGRADED"
        reason = (
            "At least one CartService operation exceeded its latency "
            "threshold in all three consecutive observations ending "
            "at the target timestamp."
        )
    else:
        label = "NOT_DEGRADED"
        reason = (
            "Neither CartService operation had three consecutive "
            "threshold exceedances ending at the target timestamp."
        )

    return {
        "label": label,
        "reason": reason,
        "evidence": evidence,
    }


def add_performance_targets(rows, windows, input_observations, horizon_steps):
    counts = Counter()

    for start_index, window in enumerate(windows):
        target_index = (
            start_index + input_observations - 1 + horizon_steps
        )

        input_end_timestamp = rows[
            start_index + input_observations - 1
        ]["_timestamp"]

        result = classify_performance(
            rows,
            target_index,
            window["interventions_in_prediction_horizon"],
            input_end_timestamp,
        )

        window["target_service_performance_degradation"] = result["label"]
        window["target_performance_reason"] = result["reason"]
        window["target_performance_evidence"] = result["evidence"]

        counts[result["label"]] += 1

    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--events", default=None)
    parser.add_argument(
        "--output-dir",
        default="ai/data_collection/processed_v4_application",
    )
    args = parser.parse_args()

    csv_path = Path(args.csv)
    metadata_path = Path(args.metadata)
    events_path = Path(args.events) if args.events else None
    output_dir = Path(args.output_dir)

    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Metadata not found: {metadata_path}")

    metadata = v3.load_metadata(metadata_path)

    rows, input_observations = v3.load_observations(
        csv_path, metadata
    )

    interval = int(metadata["sampling_interval_seconds"])
    horizon_seconds = int(metadata["prediction_horizon_seconds"])

    if interval != 30 or horizon_seconds != 60:
        raise ValueError(
            "This version requires 30-second sampling and a 60-second horizon."
        )

    horizon_steps = horizon_seconds // interval

    critical_events, all_events = v3.read_event_data(events_path)
    v3.validate_critical_events(critical_events)

    scenario = metadata.get("scenario", "Service failure")

    # Preserve v3 availability labels, event auditing and eligibility.
    windows = v3.prepare_windows(
        rows,
        all_events,
        metadata,
        input_observations,
        horizon_steps,
        scenario,
    )

    if not windows:
        raise ValueError("Not enough observations to build a window.")

    performance_counts = add_performance_targets(
        rows, windows, input_observations, horizon_steps
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    experiment_id = metadata["experiment_id"]
    jsonl_path = output_dir / f"{experiment_id}.jsonl"
    summary_path = output_dir / f"{experiment_id}.summary.json"

    if jsonl_path.exists() or summary_path.exists():
        raise FileExistsError(
            "Processed output already exists. Use a different --output-dir."
        )

    v3.write_jsonl(jsonl_path, windows)

    summary = v3.write_summary(
        summary_path,
        metadata,
        windows,
        csv_path,
        metadata_path,
        events_path,
        input_observations,
    )

    summary["input_feature_names"] = FEATURE_NAMES
    summary["performance_target"] = {
        "field": "target_service_performance_degradation",
        "labels": ["DEGRADED", "NOT_DEGRADED", "AMBIGUOUS"],
        "thresholds_ms": THRESHOLDS_MS,
        "threshold_calibration": (
            "Two times the nearest-rank 90th percentile "
            "of the 61-observation healthy baseline."
        ),
        "persistence_observations": PERSISTENCE_OBSERVATIONS,
        "sampling_interval_seconds": interval,
        "prediction_horizon_seconds": horizon_seconds,
        "semantics": (
            "Predicts sustained performance state at the target timestamp, "
            "not the exact onset of degradation."
        ),
    }
    summary["performance_target_label_counts"] = dict(performance_counts)

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
        file.write("\n")

    print("EVENT-AUDITED DATASET PREPARATION COMPLETED (v4)")
    print(f"Experiment: {experiment_id}")
    print(f"Input features: {len(FEATURE_NAMES)}")
    print(f"Input observations per window: {input_observations}")
    print(f"Prediction horizon: {horizon_seconds}s")
    print(f"Windows: {len(windows)}")

    print("\nAvailability labels:")
    for label in ("AVAILABLE", "UNAVAILABLE", "AMBIGUOUS"):
        print(f"  {label}: {summary['label_counts'].get(label, 0)}")

    print("\nPerformance labels:")
    for label in ("DEGRADED", "NOT_DEGRADED", "AMBIGUOUS"):
        print(f"  {label}: {performance_counts.get(label, 0)}")

    print("\nPrediction eligibility:")
    for name, count in sorted(
        summary["prediction_eligibility_counts"].items()
    ):
        print(f"  {name}: {count}")

    print(f"\nJSONL: {jsonl_path}")
    print(f"Summary: {summary_path}")
    print("Source files and v3 processor were not modified.")


if __name__ == "__main__":
    try:
        main()
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        ZeroDivisionError,
    ) as error:
        print(f"DATASET PREPARATION FAILED: {error}", file=sys.stderr)
        sys.exit(1)
