#!/usr/bin/env python3
"""
Prepare event-audited Service Failure time-series datasets.

Verified Recovery — AI Data Preparation v3

Features:
- 5-minute input window
- 30-second sampling interval
- 1-minute prediction horizon
- 11 observations per input sequence
- Event-aware intervention auditing
- AVAILABLE / UNAVAILABLE / AMBIGUOUS labels
- Experiment-level split groups
- Immutable raw input files

Uses Python standard library only.
"""

import argparse
import csv
import json
import math
import sys

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


FEATURE_NAMES = [
    "ready_pod_count",
    "ready_endpoint_count",
    "container_restarts_last_5m",
    "cpu_cores",
    "memory_bytes",
    "cpu_throttling_percentage",
]

REQUIRED_CSV_FIELDS = {
    "scheduled_at_utc",
    "experiment_id",
    "ready_pod_count",
    "ready_endpoint_count",
    "container_restarts_last_5m",
    "cpu_cores",
    "memory_bytes",
    "kube_state_metrics_up",
    "cadvisor_up",
    "cpu_throttling_percentage",
}

# Events that represent an intervention.
INTERVENTION_EVENTS = {
    "fault_injection_requested",
    "recovery_requested",
    "cleanup_requested",
    "safety_restore_requested",
    "stress_duration_elapsed",
    "stress_resource_deleted",
}

# Normalize equivalent event names without modifying source logs.
EVENT_ALIASES = {
    "safety_restore_requested": "recovery_requested",
    "safety_restore_verified": "recovery_verified",
}

REQUIRED_EVENTS = {
    "experiment_started",
    "fault_injection_requested",
    "failure_confirmed",
    "recovery_requested",
    "recovery_verified",
    "experiment_completed",
}


def parse_utc(value):
    """Parse an ISO-8601 timestamp and normalize it to UTC."""

    if not value:
        raise ValueError("Missing timestamp.")

    value = value.strip().replace("Z", "+00:00")

    result = datetime.fromisoformat(value)

    if result.tzinfo is None:
        raise ValueError(f"Timestamp has no timezone: {value}")

    return result.astimezone(timezone.utc)


def load_json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def load_metadata(path):
    metadata = load_json(path)

    required = [
        "experiment_id",
        "sampling_interval_seconds",
        "input_window_seconds",
        "prediction_horizon_seconds",
    ]

    for field in required:
        if field not in metadata:
            raise ValueError(f"Metadata missing required field: {field}")

    return metadata


def load_observations(path, metadata):
    """Read and validate raw telemetry observations."""

    with open(path, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        fields = set(reader.fieldnames or [])
        missing = REQUIRED_CSV_FIELDS - fields

        if missing:
            raise ValueError(f"CSV missing required fields: {sorted(missing)}")

        rows = list(reader)

    if not rows:
        raise ValueError("CSV contains no observations.")

    experiment_id = metadata["experiment_id"]

    interval = int(metadata["sampling_interval_seconds"])
    window_seconds = int(metadata["input_window_seconds"])
    horizon_seconds = int(metadata["prediction_horizon_seconds"])

    if interval <= 0 or window_seconds <= 0 or horizon_seconds <= 0:
        raise ValueError("Sampling, input window and horizon must be positive.")

    expected_rows = window_seconds // interval + 1

    if window_seconds % interval != 0:
        raise ValueError("Input window must be divisible by the sampling interval.")

    if horizon_seconds % interval != 0:
        raise ValueError(
            "Prediction horizon must be divisible by the sampling interval."
        )

    for index, row in enumerate(rows, start=1):
        if row["experiment_id"] != experiment_id:
            raise ValueError(f"Experiment ID mismatch at CSV row {index}.")

        row["_timestamp"] = parse_utc(row["scheduled_at_utc"])

        for field in FEATURE_NAMES:
            value = float(row[field])

            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {field} at CSV row {index}: {value}")

            row[field] = value

        for field in ("kube_state_metrics_up", "cadvisor_up"):
            value = float(row[field])

            if value != 1:
                raise ValueError(
                    f"Monitoring target {field} unavailable at CSV row {index}."
                )

        for field in ("ready_pod_count", "ready_endpoint_count"):
            if not row[field].is_integer():
                raise ValueError(f"{field} must be an integer.")

    for previous, current in zip(rows, rows[1:]):
        elapsed = (current["_timestamp"] - previous["_timestamp"]).total_seconds()

        if elapsed != interval:
            raise ValueError(
                f"Inconsistent sampling interval: {elapsed}s; expected {interval}s."
            )

    return rows, expected_rows


def read_event_data(path):
    """Read event timestamps and normalize supported event aliases."""

    if path is None:
        return {}, []

    if not path.exists():
        raise FileNotFoundError(f"Event log not found: {path}")

    critical_events = {}
    all_events = []

    with open(path, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        required = {"timestamp_utc", "event"}

        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError("Event CSV must contain timestamp_utc and event columns.")

        for row in reader:
            original_name = row["event"].strip()
            normalized_name = EVENT_ALIASES.get(original_name, original_name)

            timestamp = parse_utc(row["timestamp_utc"])

            event = {
                "event": original_name,
                "normalized_event": normalized_name,
                "timestamp": timestamp,
                "details": (row.get("details") or "").strip(),
            }

            all_events.append(event)

            if normalized_name in REQUIRED_EVENTS:
                if normalized_name in critical_events:
                    raise ValueError(f"Duplicate critical event: {normalized_name}")

                critical_events[normalized_name] = timestamp

    return critical_events, all_events


def classify_target(target_row, horizon_interventions):
    """Determine the target state using independent Kubernetes evidence."""

    ready_pods = int(target_row["ready_pod_count"])
    ready_endpoints = int(target_row["ready_endpoint_count"])

    evidence = {
        "ready_pod_count": ready_pods,
        "ready_endpoint_count": ready_endpoints,
    }

    observed = None

    if ready_pods > 0 and ready_endpoints > 0:
        observed = "AVAILABLE"

    elif ready_pods == 0 and ready_endpoints == 0:
        observed = "UNAVAILABLE"

    if horizon_interventions:
        return {
            "label": "AMBIGUOUS",
            "observed": observed or "INCONSISTENT",
            "phase": "intervention_in_prediction_horizon",
            "reason": (
                "An intervention occurred after the input window "
                "and at or before the prediction target."
            ),
            "evidence": evidence,
        }

    if observed == "AVAILABLE":
        return {
            "label": "AVAILABLE",
            "observed": observed,
            "phase": "confirmed_available",
            "reason": (
                "At least one Ready pod and one ready service "
                "endpoint were observed at the target timestamp."
            ),
            "evidence": evidence,
        }

    if observed == "UNAVAILABLE":
        return {
            "label": "UNAVAILABLE",
            "observed": observed,
            "phase": "confirmed_unavailable",
            "reason": (
                "Both Ready pod count and ready endpoint count "
                "were zero at the target timestamp."
            ),
            "evidence": evidence,
        }

    return {
        "label": "AMBIGUOUS",
        "observed": "INCONSISTENT",
        "phase": "inconsistent_kubernetes_evidence",
        "reason": ("Pod readiness and service endpoint evidence disagree."),
        "evidence": evidence,
    }


def determine_eligibility(
    input_rows,
    input_interventions,
    horizon_interventions,
):
    if horizon_interventions:
        return "EXCLUDE_INTERVENTION_IN_PREDICTION_HORIZON"

    stress_events = [
        event
        for event in input_interventions
        if (
            event["event"]
            in {
                "stress_duration_elapsed",
                "stress_resource_deleted",
            }
            or (
                event["event"] == "fault_injection_requested"
                and "cpu_stress" in event.get("details", "").lower()
            )
        )
    ]

    if stress_events:
        return "ELIGIBLE_FORECAST_WITH_PRIOR_CPU_STRESS"

    if input_interventions:
        return "STATE_PERSISTENCE_ONLY_INPUT_CONTAINS_INTERVENTION"

    states = []

    for row in input_rows:
        ready = row["ready_pod_count"] > 0 and row["ready_endpoint_count"] > 0

        unavailable = row["ready_pod_count"] == 0 and row["ready_endpoint_count"] == 0

        if ready:
            states.append("AVAILABLE")
        elif unavailable:
            states.append("UNAVAILABLE")
        else:
            states.append("AMBIGUOUS")

    unique_states = set(states)

    if unique_states == {"AVAILABLE"}:
        return "STATE_PERSISTENCE_ONLY_INPUT_ALREADY_AVAILABLE"

    if unique_states == {"UNAVAILABLE"}:
        return "STATE_PERSISTENCE_ONLY_INPUT_ALREADY_UNAVAILABLE"

    if "AMBIGUOUS" in unique_states:
        return "INPUT_CONTAINS_INCONSISTENT_STATE_EVIDENCE"

    return "INPUT_CONTAINS_STATE_TRANSITION"


def event_between(events, start, end):
    """Return intervention events in (start, end]."""

    return [
        event
        for event in events
        if (
            event["normalized_event"] in INTERVENTION_EVENTS
            and start < event["timestamp"] <= end
        )
    ]


def prepare_windows(
    rows,
    events,
    metadata,
    input_observations,
    horizon_steps,
    scenario,
):
    """Generate time-series windows and future target labels."""

    windows = []

    total = len(rows) - input_observations - horizon_steps + 1

    for start_index in range(total):
        input_rows = rows[start_index : start_index + input_observations]

        target_index = start_index + input_observations - 1 + horizon_steps
        target_row = rows[target_index]

        input_start = input_rows[0]["_timestamp"]
        input_end = input_rows[-1]["_timestamp"]
        target_time = target_row["_timestamp"]

        input_interventions = event_between(
            events,
            input_start,
            input_end,
        )

        horizon_interventions = event_between(
            events,
            input_end,
            target_time,
        )

        target = classify_target(
            target_row,
            horizon_interventions,
        )

        eligibility = determine_eligibility(
            input_rows,
            input_interventions,
            horizon_interventions,
        )

        feature_sequence = []

        for row in input_rows:
            observation = {
                "timestamp_utc": row["scheduled_at_utc"],
            }

            for feature in FEATURE_NAMES:
                observation[feature] = row[feature]

            feature_sequence.append(observation)

        window = {
            "experiment_id": metadata["experiment_id"],
            "scenario": scenario,
            "split_group": metadata["experiment_id"],
            "input_window_start_utc": input_rows[0]["scheduled_at_utc"],
            "input_window_end_utc": input_rows[-1]["scheduled_at_utc"],
            "target_time_utc": target_row["scheduled_at_utc"],
            "input_observation_count": len(feature_sequence),
            "prediction_horizon_seconds": int(metadata["prediction_horizon_seconds"]),
            "target_service_availability": target["label"],
            "observed_target_availability": target["observed"],
            "target_phase": target["phase"],
            "target_reason": target["reason"],
            "target_evidence": target["evidence"],
            "prediction_eligibility": eligibility,
            "interventions_in_input_window": [
                event["event"] for event in input_interventions
            ],
            "interventions_in_prediction_horizon": [
                event["event"] for event in horizon_interventions
            ],
            "input_features": feature_sequence,
        }

        windows.append(window)

    return windows


def validate_critical_events(critical_events):
    if not critical_events:
        return

    required = {
        "experiment_started",
        "experiment_completed",
    }

    missing = required - set(critical_events)

    if missing:
        raise ValueError(f"Event log missing required events: {sorted(missing)}")

    ordered = [
        "experiment_started",
        "fault_injection_requested",
        "failure_confirmed",
        "recovery_requested",
        "recovery_verified",
        "experiment_completed",
    ]

    timestamps = [
        critical_events[event] for event in ordered if event in critical_events
    ]

    if timestamps != sorted(timestamps):
        raise ValueError("Critical experiment events are not chronological.")


def write_jsonl(path, windows):
    with open(path, "w", encoding="utf-8") as file:
        for window in windows:
            file.write(
                json.dumps(
                    window,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                + "\n"
            )


def write_summary(
    path,
    metadata,
    windows,
    csv_path,
    metadata_path,
    events_path,
    input_observations,
):
    label_counts = Counter(window["target_service_availability"] for window in windows)

    eligibility_counts = Counter(window["prediction_eligibility"] for window in windows)

    summary = {
        "experiment_id": metadata["experiment_id"],
        "raw_csv": str(csv_path),
        "raw_metadata": str(metadata_path),
        "events_csv": str(events_path) if events_path else None,
        "input_feature_names": FEATURE_NAMES,
        "sampling_interval_seconds": int(metadata["sampling_interval_seconds"]),
        "input_window_seconds": int(metadata["input_window_seconds"]),
        "observations_per_input_window": input_observations,
        "prediction_horizon_seconds": int(metadata["prediction_horizon_seconds"]),
        "prediction_horizon_steps": (
            int(metadata["prediction_horizon_seconds"])
            // int(metadata["sampling_interval_seconds"])
        ),
        "total_windows": len(windows),
        "label_counts": dict(label_counts),
        "prediction_eligibility_counts": dict(eligibility_counts),
        "label_scope": (
            "Kubernetes service availability based on Ready pod "
            "and ready EndpointSlice counts; not end-to-end "
            "cart-operation success."
        ),
        "ambiguous_rows_retained": True,
        "raw_files_modified": False,
        "note": (
            "Overlapping windows from the same experiment must remain "
            "in the same train/validation/test split. Do not treat "
            "these samples as statistically independent. "
            "STATE_PERSISTENCE_ONLY samples are not clean failure-onset "
            "forecasting examples. "
            "EXCLUDE_INTERVENTION_IN_PREDICTION_HORIZON samples must "
            "not be used for spontaneous health forecasting."
        ),
    }

    with open(path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    return summary


def main():
    parser = argparse.ArgumentParser(
        description=("Prepare event-audited Service failure time-series datasets.")
    )

    parser.add_argument("--csv", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--events", default=None)

    parser.add_argument(
        "--output-dir",
        default="ai/data_collection/processed_v3",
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
            raise FileNotFoundError(f"Metadata not found: {metadata_path}")

        metadata = load_metadata(metadata_path)

        rows, input_observations = load_observations(
            csv_path,
            metadata,
        )

        critical_events, all_events = read_event_data(events_path)

        validate_critical_events(critical_events)

        interval = int(metadata["sampling_interval_seconds"])
        horizon_seconds = int(metadata["prediction_horizon_seconds"])

        horizon_steps = horizon_seconds // interval

        scenario = metadata.get(
            "scenario",
            "Service failure",
        )

        windows = prepare_windows(
            rows,
            all_events,
            metadata,
            input_observations,
            horizon_steps,
            scenario,
        )

        if not windows:
            raise ValueError("Not enough observations to build a single window.")

        output_dir.mkdir(parents=True, exist_ok=True)

        experiment_id = metadata["experiment_id"]

        jsonl_path = output_dir / f"{experiment_id}.jsonl"
        summary_path = output_dir / f"{experiment_id}.summary.json"

        if jsonl_path.exists() or summary_path.exists():
            raise FileExistsError(
                "Processed output already exists. "
                "Choose a different --output-dir to avoid overwriting it."
            )

        write_jsonl(jsonl_path, windows)

        summary = write_summary(
            summary_path,
            metadata,
            windows,
            csv_path,
            metadata_path,
            events_path,
            input_observations,
        )

        print("EVENT-AUDITED DATASET PREPARATION COMPLETED (v3)")
        print(f"Experiment: {experiment_id}")
        print(f"Input window: {metadata['input_window_seconds']}s")
        print(f"Prediction horizon: {horizon_seconds}s = {horizon_steps} sample steps")
        print(f"Windows: {len(windows)}")

        print("\nLabels:")

        for label in ("AVAILABLE", "UNAVAILABLE", "AMBIGUOUS"):
            print(f"  {label}: {summary['label_counts'].get(label, 0)}")

        print("\nPrediction eligibility:")

        for name, count in sorted(summary["prediction_eligibility_counts"].items()):
            print(f"  {name}: {count}")

        print(f"\nJSONL: {jsonl_path}")
        print(f"Summary: {summary_path}")
        print("Raw CSV, metadata, and event log were not modified.")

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
