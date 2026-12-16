#!/usr/bin/env python3
"""Derive six-feature datasets from all v5 application datasets."""

import argparse
import json
from pathlib import Path

INFRA_FEATURES = [
    "ready_pod_count",
    "ready_endpoint_count",
    "container_restarts_last_5m",
    "cpu_cores",
    "memory_bytes",
    "cpu_throttling_percentage",
]

LATENCY_FEATURES = {
    "cartservice_additem_p95_ms",
    "cartservice_getcart_p95_ms",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        default="ai/data_collection/processed_v5_application",
    )
    parser.add_argument(
        "--output-dir",
        default="ai/data_collection/processed_v5_infrastructure_only",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    source = Path(args.source_dir)
    output = Path(args.output_dir)

    files = sorted(source.glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No JSONL datasets found in {source}")

    output.mkdir(parents=True, exist_ok=True)
    total = 0

    for source_jsonl in files:
        experiment = source_jsonl.stem
        source_summary = source / f"{experiment}.summary.json"
        destination_jsonl = output / source_jsonl.name
        destination_summary = output / source_summary.name

        if not source_summary.is_file():
            raise FileNotFoundError(source_summary)

        if not args.overwrite and (
            destination_jsonl.exists() or destination_summary.exists()
        ):
            raise FileExistsError(
                f"Output exists for {experiment}; use --overwrite explicitly."
            )

        windows = [
            json.loads(line)
            for line in source_jsonl.read_text().splitlines()
            if line.strip()
        ]

        for window in windows:
            for observation in window["input_features"]:
                missing = (
                    set(INFRA_FEATURES) | LATENCY_FEATURES
                ) - set(observation)

                if missing:
                    raise ValueError(
                        f"{experiment}: missing input features {sorted(missing)}"
                    )

                for feature in LATENCY_FEATURES:
                    del observation[feature]

        with destination_jsonl.open("w", encoding="utf-8") as file:
            for window in windows:
                file.write(json.dumps(
                    window,
                    separators=(",", ":"),
                    allow_nan=False,
                ) + "\n")

        summary = json.loads(source_summary.read_text())
        summary["input_feature_names"] = INFRA_FEATURES
        summary["feature_variant"] = "INFRASTRUCTURE_ONLY"
        summary["input_feature_count"] = len(INFRA_FEATURES)
        summary["derived_from"] = str(source_jsonl)
        summary["target_labels_preserved"] = True
        summary["latency_features_removed_from_model_inputs"] = sorted(
            LATENCY_FEATURES
        )

        with destination_summary.open("w", encoding="utf-8") as file:
            json.dump(summary, file, indent=2)
            file.write("\n")

        total += len(windows)
        print(f"{experiment}: {len(windows)} windows, 6 features")

    print(f"\nCompleted: {len(files)} experiments, {total} windows.")
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
