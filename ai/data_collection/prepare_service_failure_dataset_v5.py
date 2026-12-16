#!/usr/bin/env python3
"""Prepare event-audited datasets with future performance targets."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import prepare_service_failure_dataset_v3 as v3


FEATURE_NAMES = list(v3.FEATURE_NAMES) + [
    "cartservice_additem_p95_ms",
    "cartservice_getcart_p95_ms",
]

THRESHOLDS_MS = {
    "cartservice_additem_p95_ms": 7.467,
    "cartservice_getcart_p95_ms": 5.625,
}

# Use the original v3 availability and windowing logic with eight features.
v3.FEATURE_NAMES = FEATURE_NAMES
v3.REQUIRED_CSV_FIELDS = v3.REQUIRED_CSV_FIELDS | set(FEATURE_NAMES)


def classify_performance(rows, input_end_index, horizon_interventions):
    """Evaluate performance using future observations only."""

    future_rows = rows[
        input_end_index + 1:input_end_index + 3
    ]

    if len(future_rows) != 2:
        raise ValueError("Expected exactly two future observations.")

    input_rows = rows[
        input_end_index - 10:input_end_index + 1
    ]

    if len(input_rows) != 11:
        raise ValueError("Expected exactly eleven input observations.")

    evidence = {
        "prediction_horizon_observations": 2,
        "input_window_observations": 11,
        "thresholds_ms": THRESHOLDS_MS,
        "input_window": {},
        "future_observations": {},
        "future_degraded_operations": [],
    }

    future_degraded = []
    input_any_breach = False
    endpoint_any_breach = False

    for feature, threshold in THRESHOLDS_MS.items():
        input_values = [float(row[feature]) for row in input_rows]
        future_values = [float(row[feature]) for row in future_rows]

        input_breaches = [value > threshold for value in input_values]
        future_breaches = [value > threshold for value in future_values]

        persistent_future = all(future_breaches)

        input_any_breach = input_any_breach or any(input_breaches)
        endpoint_any_breach = (
            endpoint_any_breach or input_breaches[-1]
        )

        evidence["input_window"][feature] = {
            "values_ms": input_values,
            "threshold_breaches": input_breaches,
            "breach_count": sum(input_breaches),
            "input_endpoint_value_ms": input_values[-1],
            "input_endpoint_breached": input_breaches[-1],
        }

        evidence["future_observations"][feature] = {
            "timestamps_utc": [
                row["scheduled_at_utc"] for row in future_rows
            ],
            "values_ms": future_values,
            "threshold_breaches": future_breaches,
            "persistent_future_exceedance": persistent_future,
        }

        if persistent_future:
            future_degraded.append(feature)

    evidence["future_degraded_operations"] = future_degraded
    evidence["input_window_any_latency_breach"] = input_any_breach
    evidence["input_endpoint_any_latency_breach"] = endpoint_any_breach

    if horizon_interventions:
        label = "AMBIGUOUS"
        forecast_status = "INTERVENTION_IN_PREDICTION_HORIZON"
        reason = (
            "An intervention occurred during the prediction horizon."
        )

    elif future_degraded:
        label = "DEGRADED"

        if endpoint_any_breach:
            forecast_status = "DEGRADATION_VISIBLE_AT_INPUT_ENDPOINT"
        elif input_any_breach:
            forecast_status = "PRIOR_ISOLATED_BREACH_IN_INPUT"
        else:
            forecast_status = "DEGRADATION_NOT_YET_VISIBLE_IN_INPUT"

        reason = (
            "At least one CartService operation exceeded its latency "
            "threshold in both future observations."
        )

    else:
        label = "NOT_DEGRADED"
        forecast_status = "NO_SUSTAINED_FUTURE_DEGRADATION"
        reason = (
            "Neither CartService operation exceeded its threshold "
            "in both future observations."
        )

    return {
        "label": label,
        "forecast_status": forecast_status,
        "reason": reason,
        "evidence": evidence,
    }


def add_performance_targets(rows, windows, input_observations, horizon_steps):
    label_counts = Counter()
    status_counts = Counter()

    for start_index, window in enumerate(windows):
        input_end_index = start_index + input_observations - 1
        target_index = input_end_index + horizon_steps

        if horizon_steps != 2 or target_index != input_end_index + 2:
            raise ValueError("Expected a two-observation prediction horizon.")

        result = classify_performance(
            rows,
            input_end_index,
            window["interventions_in_prediction_horizon"],
        )

        window["target_service_performance_degradation"] = result["label"]
        window["performance_forecast_status"] = result["forecast_status"]
        window["target_performance_reason"] = result["reason"]
        window["target_performance_evidence"] = result["evidence"]

        window["performance_target_time_utc"] = (
            rows[target_index]["scheduled_at_utc"]
        )

        label_counts[result["label"]] += 1
        status_counts[result["forecast_status"]] += 1

    return label_counts, status_counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--events", default=None)
    parser.add_argument(
        "--output-dir",
        default="ai/data_collection/processed_v5_application",
    )

    args = parser.parse_args()

    csv_path = Path(args.csv)
    metadata_path = Path(args.metadata)
    events_path = Path(args.events) if args.events else None
    output_dir = Path(args.output_dir)

    try:
        if not csv_path.is_file():
            raise FileNotFoundError(f"CSV not found: {csv_path}")

        if not metadata_path.is_file():
            raise FileNotFoundError(
                f"Metadata not found: {metadata_path}"
            )

        metadata = v3.load_metadata(metadata_path)

        rows, input_observations = v3.load_observations(
            csv_path, metadata
        )

        interval = int(metadata["sampling_interval_seconds"])
        horizon_seconds = int(metadata["prediction_horizon_seconds"])

        if interval != 30 or horizon_seconds != 60:
            raise ValueError(
                "v5 requires 30-second sampling and a 60-second horizon."
            )

        horizon_steps = horizon_seconds // interval

        critical_events, all_events = v3.read_event_data(events_path)
        v3.validate_critical_events(critical_events)

        scenario = metadata.get("scenario", "Service failure")

        # Preserve v3 availability labels and intervention auditing.
        windows = v3.prepare_windows(
            rows,
            all_events,
            metadata,
            input_observations,
            horizon_steps,
            scenario,
        )

        if not windows:
            raise ValueError("Not enough observations to build windows.")

        performance_counts, status_counts = add_performance_targets(
            rows,
            windows,
            input_observations,
            horizon_steps,
        )

        output_dir.mkdir(parents=True, exist_ok=True)

        experiment_id = metadata["experiment_id"]
        jsonl_path = output_dir / f"{experiment_id}.jsonl"
        summary_path = output_dir / f"{experiment_id}.summary.json"

        if jsonl_path.exists() or summary_path.exists():
            raise FileExistsError(
                "Output already exists. Use a different --output-dir."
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
            "future_observations_required": 2,
            "sampling_interval_seconds": interval,
            "prediction_horizon_seconds": horizon_seconds,
            "label_definition": (
                "DEGRADED if either CartService operation exceeds "
                "its threshold in both future observations. Only "
                "observations after the input window are used."
            ),
            "forecast_status_definitions": {
                "DEGRADATION_NOT_YET_VISIBLE_IN_INPUT": (
                    "Future degradation with no latency threshold "
                    "breach anywhere in the input window."
                ),
                "PRIOR_ISOLATED_BREACH_IN_INPUT": (
                    "Future degradation with an earlier input breach, "
                    "but no breach at the input endpoint."
                ),
                "DEGRADATION_VISIBLE_AT_INPUT_ENDPOINT": (
                    "Future degradation with a threshold breach already "
                    "visible at the end of the input window."
                ),
                "INTERVENTION_IN_PREDICTION_HORIZON": (
                    "Future target contaminated by an intervention."
                ),
                "NO_SUSTAINED_FUTURE_DEGRADATION": (
                    "Neither operation exceeds its threshold in both "
                    "future observations."
                ),
            },
            "semantics": (
                "Predicts sustained performance degradation during "
                "the next 60 seconds. A clean latency input does not "
                "necessarily mean no fault injection was already active."
            ),
        }

        summary["performance_target_label_counts"] = dict(
            performance_counts
        )
        summary["performance_forecast_status_counts"] = dict(
            status_counts
        )

        with summary_path.open("w", encoding="utf-8") as file:
            json.dump(summary, file, indent=2)
            file.write("\n")

        print("EVENT-AUDITED DATASET PREPARATION COMPLETED (v5)")
        print(f"Experiment: {experiment_id}")
        print(f"Input features: {len(FEATURE_NAMES)}")
        print(f"Input observations: {input_observations}")
        print(f"Prediction horizon: {horizon_seconds}s")
        print(f"Windows: {len(windows)}")

        print("\nAvailability labels:")
        for label in ("AVAILABLE", "UNAVAILABLE", "AMBIGUOUS"):
            print(f"  {label}: {summary['label_counts'].get(label, 0)}")

        print("\nPerformance labels:")
        for label in ("DEGRADED", "NOT_DEGRADED", "AMBIGUOUS"):
            print(f"  {label}: {performance_counts.get(label, 0)}")

        print("\nPerformance forecast status:")
        for status, count in sorted(status_counts.items()):
            print(f"  {status}: {count}")

        print(f"\nJSONL: {jsonl_path}")
        print(f"Summary: {summary_path}")
        print("v3, v4, and all source datasets were left unchanged.")

    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        ZeroDivisionError,
    ) as error:
        print(f"DATASET PREPARATION FAILED: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
