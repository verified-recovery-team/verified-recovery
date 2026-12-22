import csv
import json
import math
import re
import statistics
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


NODES = [
    "adservice",
    "cartservice",
    "checkoutservice",
    "currencyservice",
    "emailservice",
    "frontend",
    "paymentservice",
    "productcatalogservice",
    "recommendationservice",
    "shippingservice",
    "redis-cart",
]

CHANNELS = ["cpu", "mem", "latency-50", "latency-90", "workload"]

ROOT_CAUSES = [
    "checkoutservice",
    "currencyservice",
    "emailservice",
    "productcatalogservice",
    "recommendationservice",
]

FAULT_TYPES = ["cpu", "delay", "disk", "loss", "mem", "socket"]

LABEL_MAP = {name: i for i, name in enumerate(ROOT_CAUSES)}
FAULT_MAP = {name: i for i, name in enumerate(FAULT_TYPES)}

BEFORE = 60
AFTER = 60
SEQ_LEN = BEFORE + AFTER


def epoch_seconds(value):
    if value is None:
        return None

    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.timestamp()

    if isinstance(value, date):
        return datetime(
            value.year, value.month, value.day,
            tzinfo=timezone.utc
        ).timestamp()

    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        try:
            parsed = datetime.fromisoformat(
                str(value).strip().replace("Z", "+00:00")
            )
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed.timestamp()
        except ValueError:
            return None

    if not math.isfinite(number):
        return None

    magnitude = abs(number)
    if magnitude >= 1e17:
        number /= 1e9
    elif magnitude >= 1e14:
        number /= 1e6
    elif magnitude >= 1e11:
        number /= 1e3

    return number


def injection_time(path):
    if not path.is_file():
        raise RuntimeError(f"Missing injection timestamp: {path}")

    content = path.read_text(errors="replace").strip()

    for candidate in [content] + content.splitlines():
        parsed = epoch_seconds(candidate.strip())
        if parsed is not None:
            return parsed

        match = re.search(
            r"(?<!\d)(\d{10,}(?:\.\d+)?)(?!\d)",
            candidate
        )
        if match:
            parsed = epoch_seconds(match.group(1))
            if parsed is not None:
                return parsed

    raise RuntimeError(f"Cannot parse injection timestamp: {path}")


def build_feature_map():
    mapping = {}

    for node in NODES[:-1]:
        for channel in CHANNELS:
            mapping[(node, channel)] = f"{node}_{channel}"

    mapping[("redis-cart", "cpu")] = "redis_cpu"
    mapping[("redis-cart", "mem")] = "redis_mem"

    return mapping


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_graph(path):
    graph = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(graph.get("nodes"), list):
        raise RuntimeError("Graph JSON does not contain a nodes list.")

    if not isinstance(graph.get("edges"), list):
        raise RuntimeError("Graph JSON does not contain an edges list.")

    graph_nodes = [node["id"] for node in graph["nodes"]]

    if len(graph_nodes) != 11 or set(graph_nodes) != set(NODES):
        raise RuntimeError(
            f"Unexpected graph nodes: {graph_nodes}"
        )

    if len(graph["edges"]) != 15:
        raise RuntimeError(
            f"Expected 15 edges, found {len(graph[edges])}."
        )

    node_index = {node: i for i, node in enumerate(NODES)}

    adjacency = np.zeros((11, 11), dtype=np.float32)
    edge_pairs = []

    for edge in graph["edges"]:
        source = edge["source"]
        target = edge["target"]

        if source not in node_index or target not in node_index:
            raise RuntimeError(f"Unknown graph endpoint: {edge}")

        adjacency[node_index[source], node_index[target]] = 1.0
        edge_pairs.append((source, target))

    edge_index = np.asarray(
        [
            [node_index[source] for source, target in edge_pairs],
            [node_index[target] for source, target in edge_pairs],
        ],
        dtype=np.int64,
    )

    graph_output = {
        "nodes": [
            {
                "index": i,
                "id": node,
                "type": next(
                    item["type"]
                    for item in graph["nodes"]
                    if item["id"] == node
                ),
            }
            for i, node in enumerate(NODES)
        ],
        "edges": [
            {"source": source, "target": target}
            for source, target in edge_pairs
        ],
        "directed": True,
        "node_order": NODES,
    }

    return adjacency, edge_index, graph_output


def parse_case(case_dir):
    match = re.fullmatch(
        r"re2ob_(.+)_(cpu|delay|disk|loss|mem|socket)_([123])",
        case_dir.name,
    )

    if not match:
        raise RuntimeError(f"Unexpected case name: {case_dir.name}")

    root_cause, fault_type, repetition = match.groups()

    if root_cause not in LABEL_MAP:
        raise RuntimeError(f"Unknown root cause: {root_cause}")

    return root_cause, fault_type, int(repetition)


def to_float(value):
    if value is None:
        return np.nan
    try:
        number = float(value)
        return number if math.isfinite(number) else np.nan
    except (ValueError, TypeError, OverflowError):
        return np.nan


def main(dataset, graph_path, output):
    feature_map = build_feature_map()
    feature_columns = sorted(set(feature_map.values()))

    adjacency, edge_index, graph_output = load_graph(graph_path)

    feature_mask = np.ones((11, 5), dtype=bool)
    feature_mask[10, 2:] = False

    case_dirs = sorted(
        path for path in dataset.glob("re2ob_*")
        if path.is_dir()
    )

    if len(case_dirs) != 90:
        raise RuntimeError(
            f"Expected 90 case directories; found {len(case_dirs)}."
        )

    sequences = []
    records = []

    print("Reading 90 metric datasets...")

    for case_number, case_dir in enumerate(case_dirs, 1):
        root_cause, fault_type, repetition = parse_case(case_dir)

        metrics_path = case_dir / "metrics.parquet"
        inject_path = case_dir / "inject_time.txt"

        if not metrics_path.is_file():
            raise RuntimeError(f"Missing metrics file: {metrics_path}")

        inject = injection_time(inject_path)
        inject_second = int(round(inject))

        table = pq.read_table(metrics_path)

        required = {"time", *feature_columns}
        missing_columns = required - set(table.column_names)

        if missing_columns:
            raise RuntimeError(
                f"{case_dir.name}: missing selected columns: "
                f"{sorted(missing_columns)}"
            )

        timestamps = [
            epoch_seconds(value)
            for value in table["time"].to_pylist()
        ]

        if any(value is None for value in timestamps):
            raise RuntimeError(
                f"{case_dir.name}: invalid timestamps found."
            )

        rounded = [int(round(value)) for value in timestamps]

        if len(set(rounded)) != len(rounded):
            raise RuntimeError(
                f"{case_dir.name}: duplicate timestamps found."
            )

        if any(
            rounded[i] >= rounded[i + 1]
            for i in range(len(rounded) - 1)
        ):
            raise RuntimeError(
                f"{case_dir.name}: timestamps are not strictly increasing."
            )

        lookup = {second: i for i, second in enumerate(rounded)}

        expected = list(
            range(inject_second - BEFORE, inject_second + AFTER)
        )

        missing_seconds = [
            second for second in expected if second not in lookup
        ]

        if missing_seconds:
            raise RuntimeError(
                f"{case_dir.name}: requested window is incomplete; "
                f"missing {len(missing_seconds)} timestamps. "
                f"First missing: {missing_seconds[:5]}"
            )

        selected_rows = [lookup[second] for second in expected]

        sequence = np.full((SEQ_LEN, 11, 5), np.nan, dtype=np.float32)

        for (node, channel), column in feature_map.items():
            node_i = NODES.index(node)
            channel_i = CHANNELS.index(channel)
            values = table[column].to_pylist()

            sequence[:, node_i, channel_i] = np.asarray(
                [to_float(values[row]) for row in selected_rows],
                dtype=np.float32,
            )

        sequences.append(sequence)

        records.append({
            "case_id": case_dir.name,
            "root_cause": root_cause,
            "label": LABEL_MAP[root_cause],
            "fault_type": fault_type,
            "fault_type_label": FAULT_MAP[fault_type],
            "repetition": repetition,
            "injection_time_epoch_s": inject,
            "window_start_epoch_s": expected[0],
            "window_end_epoch_s": expected[-1],
        })

        if case_number % 15 == 0:
            print(f"  Processed {case_number}/90 cases")

    raw = np.stack(sequences).astype(np.float32)
    labels = np.asarray(
        [record["label"] for record in records],
        dtype=np.int64,
    )
    fault_labels = np.asarray(
        [record["fault_type_label"] for record in records],
        dtype=np.int64,
    )

    observation_mask = (
        np.isfinite(raw)
        & feature_mask[None, None, :, :]
    )

    if raw.shape != (90, 120, 11, 5):
        raise RuntimeError(f"Unexpected tensor shape: {raw.shape}")

    label_counts = Counter(record["root_cause"] for record in records)
    fault_counts = Counter(record["fault_type"] for record in records)

    if label_counts != {name: 18 for name in LABEL_MAP}:
        raise RuntimeError(f"Unexpected root-cause distribution: {label_counts}")

    if fault_counts != {name: 15 for name in FAULT_MAP}:
        raise RuntimeError(f"Unexpected fault distribution: {fault_counts}")

    print("All 90 cases loaded.")
    print("Raw tensor shape:", raw.shape)
    print("Observed feature channels:", int(feature_mask.sum()))

    # Save raw tensors and graph artifacts.
    np.save(output / "X_raw.npy", raw, allow_pickle=False)
    np.save(
        output / "observation_mask.npy",
        observation_mask,
        allow_pickle=False,
    )
    np.save(output / "feature_mask.npy", feature_mask, allow_pickle=False)
    np.save(output / "labels.npy", labels, allow_pickle=False)
    np.save(output / "fault_type_labels.npy", fault_labels, allow_pickle=False)
    np.save(output / "edge_index.npy", edge_index, allow_pickle=False)
    np.save(output / "adjacency.npy", adjacency, allow_pickle=False)

    (output / "graph.json").write_text(
        json.dumps(graph_output, indent=2),
        encoding="utf-8",
    )

    (output / "label_map.json").write_text(
        json.dumps(
            {
                "root_cause_labels": LABEL_MAP,
                "fault_type_labels": FAULT_MAP,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Case manifest.
    write_csv(
        output / "case_manifest.csv",
        records,
        [
            "case_id", "root_cause", "label",
            "fault_type", "fault_type_label", "repetition",
            "injection_time_epoch_s",
            "window_start_epoch_s", "window_end_epoch_s",
        ],
    )

    # Node and feature mapping.
    feature_rows = []
    for ni, node in enumerate(NODES):
        for fi, channel in enumerate(CHANNELS):
            feature_rows.append({
                "node_index": ni,
                "node": node,
                "feature_index": fi,
                "channel": channel,
                "source_column": feature_map.get((node, channel), ""),
                "available": bool(feature_mask[ni, fi]),
            })

    write_csv(
        output / "node_feature_map.csv",
        feature_rows,
        [
            "node_index", "node", "feature_index",
            "channel", "source_column", "available",
        ],
    )

    # Sequence-level missing-value report.
    feature_audit = []

    for ni, node in enumerate(NODES):
        for fi, channel in enumerate(CHANNELS):
            values = raw[:, :, ni, fi]
            finite = values[np.isfinite(values)]

            feature_audit.append({
                "node": node,
                "channel": channel,
                "available": bool(feature_mask[ni, fi]),
                "observed_values": int(finite.size),
                "missing_values": int(values.size - finite.size),
                "missing_percent": (
                    100.0 * (values.size - finite.size) / values.size
                ),
                "minimum": float(finite.min()) if finite.size else "",
                "maximum": float(finite.max()) if finite.size else "",
            })

    write_csv(
        output / "sequence_feature_audit.csv",
        feature_audit,
        [
            "node", "channel", "available",
            "observed_values", "missing_values",
            "missing_percent", "minimum", "maximum",
        ],
    )

    # Three folds. Each repetition is held out once.
    fold_summaries = []

    for fold_number, held_out in enumerate((1, 2, 3), 1):
        fold_dir = output / f"fold_{fold_number}"
        fold_dir.mkdir(exist_ok=True)

        test_indices = np.asarray(
            [i for i, r in enumerate(records) if r["repetition"] == held_out],
            dtype=np.int64,
        )
        train_indices = np.asarray(
            [i for i, r in enumerate(records) if r["repetition"] != held_out],
            dtype=np.int64,
        )

        if len(train_indices) != 60 or len(test_indices) != 30:
            raise RuntimeError(
                f"Fold {fold_number}: incorrect split sizes."
            )

        train_labels = Counter(labels[train_indices].tolist())
        test_labels = Counter(labels[test_indices].tolist())

        if train_labels != {i: 12 for i in range(5)}:
            raise RuntimeError(f"Fold {fold_number}: unbalanced training labels.")

        if test_labels != {i: 6 for i in range(5)}:
            raise RuntimeError(f"Fold {fold_number}: unbalanced test labels.")

        # Calculate imputation medians from training cases only.
        medians = np.zeros((11, 5), dtype=np.float64)

        for ni in range(11):
            for fi in range(5):
                if not feature_mask[ni, fi]:
                    continue

                training_values = raw[
                    train_indices, :, ni, fi
                ]
                finite = training_values[np.isfinite(training_values)]

                if not finite.size:
                    raise RuntimeError(
                        f"Fold {fold_number}: no training data for "
                        f"{NODES[ni]}/{CHANNELS[fi]}."
                    )

                medians[ni, fi] = np.median(finite)

        # Impute/interpolate each sequence independently.
        filled = raw.copy()
        time_axis = np.arange(SEQ_LEN)

        for ci in range(90):
            for ni in range(11):
                for fi in range(5):
                    series = filled[ci, :, ni, fi]

                    if not feature_mask[ni, fi]:
                        series[:] = 0.0
                        continue

                    valid = np.isfinite(series)

                    if not valid.any():
                        series[:] = medians[ni, fi]
                    elif not valid.all():
                        series[:] = np.interp(
                            time_axis,
                            time_axis[valid],
                            series[valid],
                        )

        # Fit normalization using training cases only.
        means = np.zeros((11, 5), dtype=np.float64)
        scales = np.ones((11, 5), dtype=np.float64)

        for ni in range(11):
            for fi in range(5):
                if not feature_mask[ni, fi]:
                    continue

                values = filled[train_indices, :, ni, fi].astype(np.float64)
                means[ni, fi] = values.mean()
                std = values.std()
                scales[ni, fi] = std if std > 1e-8 else 1.0

        normalized = (
            filled - means[None, None, :, :]
        ) / scales[None, None, :, :]

        for ni in range(11):
            for fi in range(5):
                if not feature_mask[ni, fi]:
                    normalized[:, :, ni, fi] = 0.0

        normalized = normalized.astype(np.float32)

        if not np.isfinite(normalized).all():
            raise RuntimeError(
                f"Fold {fold_number}: non-finite normalized values."
            )

        X_train = normalized[train_indices]
        X_test = normalized[test_indices]
        y_train = labels[train_indices]
        y_test = labels[test_indices]

        np.save(fold_dir / "X_train.npy", X_train, allow_pickle=False)
        np.save(fold_dir / "X_test.npy", X_test, allow_pickle=False)
        np.save(fold_dir / "y_train.npy", y_train, allow_pickle=False)
        np.save(fold_dir / "y_test.npy", y_test, allow_pickle=False)

        np.save(
            fold_dir / "observation_mask_train.npy",
            observation_mask[train_indices],
            allow_pickle=False,
        )
        np.save(
            fold_dir / "observation_mask_test.npy",
            observation_mask[test_indices],
            allow_pickle=False,
        )

        np.save(
            fold_dir / "fault_type_train.npy",
            fault_labels[train_indices],
            allow_pickle=False,
        )
        np.save(
            fold_dir / "fault_type_test.npy",
            fault_labels[test_indices],
            allow_pickle=False,
        )

        normalization = {
            "method": "z-score",
            "training_cases_only": True,
            "held_out_repetition": held_out,
            "training_repetitions": [
                r for r in (1, 2, 3) if r != held_out
            ],
            "training_medians": medians.tolist(),
            "means": means.tolist(),
            "scales": scales.tolist(),
        }

        (fold_dir / "normalization.json").write_text(
            json.dumps(normalization, indent=2),
            encoding="utf-8",
        )

        def split_rows(indices):
            return [
                {
                    "case_index": int(i),
                    "case_id": records[i]["case_id"],
                    "label": records[i]["label"],
                    "root_cause": records[i]["root_cause"],
                    "fault_type": records[i]["fault_type"],
                    "repetition": records[i]["repetition"],
                }
                for i in indices
            ]

        split_fields = [
            "case_index", "case_id", "label",
            "root_cause", "fault_type", "repetition",
        ]

        write_csv(
            fold_dir / "train_cases.csv",
            split_rows(train_indices),
            split_fields,
        )
        write_csv(
            fold_dir / "test_cases.csv",
            split_rows(test_indices),
            split_fields,
        )

        fold_summaries.append({
            "fold": fold_number,
            "held_out_repetition": held_out,
            "train_cases": len(train_indices),
            "test_cases": len(test_indices),
            "train_shape": list(X_train.shape),
            "test_shape": list(X_test.shape),
            "train_label_counts": {
                ROOT_CAUSES[i]: int(train_labels[i])
                for i in range(5)
            },
            "test_label_counts": {
                ROOT_CAUSES[i]: int(test_labels[i])
                for i in range(5)
            },
        })

        print(
            f"Fold {fold_number} complete: "
            f"{len(train_indices)} train, {len(test_indices)} test."
        )

    summary = {
        "status": "PREPARATION_PASSED",
        "case_count": 90,
        "raw_tensor_shape": list(raw.shape),
        "observation_mask_shape": list(observation_mask.shape),
        "feature_mask_shape": list(feature_mask.shape),
        "selected_feature_count": int(feature_mask.sum()),
        "node_count": len(NODES),
        "edge_count": int(edge_index.shape[1]),
        "channel_order": CHANNELS,
        "node_order": NODES,
        "window": {
            "before_injection_seconds": BEFORE,
            "from_injection_seconds": AFTER,
            "length": SEQ_LEN,
            "range": "injection-60s through injection+59s",
            "sampling_interval_seconds": 1,
        },
        "root_cause_labels": LABEL_MAP,
        "fault_type_labels": FAULT_MAP,
        "folds": fold_summaries,
        "imputation": (
            "Linear interpolation within each sequence; fully missing "
            "sequences use training-fold medians."
        ),
        "normalization": (
            "Per-node and per-feature z-score, fitted on training cases only."
        ),
        "original_dataset_modified": False,
    }

    (output / "preparation_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n========== VALIDATION RESULTS ==========")
    print("Status:", summary["status"])
    print("Cases:", summary["case_count"])
    print("Tensor:", summary["raw_tensor_shape"])
    print("Nodes:", summary["node_count"])
    print("Edges:", summary["edge_count"])
    print("Available feature channels:", summary["selected_feature_count"])
    print("Root-cause distribution:", dict(label_counts))
    print("Fault-type distribution:", dict(fault_counts))
    print("Folds: 3")
    print("Original dataset modified: NO")
    print("\nAll preparation checks passed.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    main(args.dataset, args.graph, args.output)
