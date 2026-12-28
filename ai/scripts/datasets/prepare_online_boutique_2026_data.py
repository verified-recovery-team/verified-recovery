#!/usr/bin/env python3
"""Prepare the 2026 Online Boutique campaigns as a separate RCA dataset.

Reads the original ZIP archives without extracting or modifying them.
Keeps raw feature values and source/campaign metadata. No model training.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict, OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

import numpy as np


NODES = [
    "adservice", "cartservice", "checkoutservice", "currencyservice",
    "emailservice", "frontend", "paymentservice", "productcatalogservice",
    "recommendationservice", "shippingservice", "redis-cart",
]
SERVICES = NODES[:-1]

CHANNELS = ["cpu", "mem", "latency_50", "latency_90", "workload"]

ROOT_CAUSES = [
    "checkoutservice", "currencyservice", "emailservice",
    "productcatalogservice", "recommendationservice",
]
FAULT_TYPES = ["cpu", "delay", "disk", "loss", "mem", "socket", "failure"]

LABEL_MAP = {name: i for i, name in enumerate(ROOT_CAUSES)}
FAULT_MAP = {name: i for i, name in enumerate(FAULT_TYPES)}

BEFORE = 60
AFTER = 60
SEQ_LEN = BEFORE + AFTER

ANOMALY_PATTERN = re.compile(
    r"injection_(checkoutservice|currencyservice|emailservice|"
    r"productcatalogservice|recommendationservice)_"
    r"(cpu|delay|disk|loss|mem|socket)_(\d+)\.txt$"
)
FAILURE_PATTERN = re.compile(
    r"failure_(checkoutservice|currencyservice|emailservice|"
    r"productcatalogservice|recommendationservice)_(\d+)\.txt$"
)
METRIC_WINDOW_PATTERN = re.compile(
    r"metrics_(\d{8}-\d{6})_(\d{8}-\d{6})\.json$"
)

MANIFEST_FIELDS = [
    "case_id", "campaign", "source_archive", "case_file",
    "root_cause", "label", "fault_type", "fault_type_label",
    "repetition", "injection_id", "injection_start_epoch_s",
    "injection_end_epoch_s", "injection_duration_seconds",
    "duration_over_900_seconds", "window_start_epoch_s",
    "window_end_epoch_s", "observed_value_fraction",
    "signal_status",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(array: np.ndarray) -> str:
    """Hash raw service features using a stable NaN representation."""
    a = np.asarray(array, dtype="<f4").copy()
    sentinel = np.float32(-3.4028235e38)
    a[~np.isfinite(a)] = sentinel
    return hashlib.sha256(a.tobytes()).hexdigest()


def to_float(value) -> float:
    if value is None:
        return float("nan")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return float("nan")
    return number if math.isfinite(number) else float("nan")


def parse_window(filename: str):
    match = METRIC_WINDOW_PATTERN.search(filename)
    if not match:
        return None
    start = datetime.strptime(match.group(1), "%Y%m%d-%H%M%S")
    end = datetime.strptime(match.group(2), "%Y%m%d-%H%M%S")
    return start, end


def parse_key_value_file(text: str) -> dict[str, str]:
    fields = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, value = line.split(":", 1)
        fields[key.strip().lower()] = value.strip()
    return fields


def parse_injections(z: ZipFile, campaign: str, archive_name: str):
    marker = (
        "/injections/" if campaign == "anomaly"
        else "/injections_failures/"
    )
    records = []

    for info in z.infolist():
        if info.is_dir() or marker not in "/" + info.filename:
            continue
        if not info.filename.endswith(".txt"):
            continue

        filename = Path(info.filename).name
        match = (
            ANOMALY_PATTERN.fullmatch(filename)
            if campaign == "anomaly"
            else FAILURE_PATTERN.fullmatch(filename)
        )
        if not match:
            raise ValueError(f"Unexpected injection filename: {filename}")

        if campaign == "anomaly":
            service, fault, repetition_text = match.groups()
        else:
            service, repetition_text = match.groups()
            fault = "failure"

        fields = parse_key_value_file(
            z.read(info).decode("utf-8", errors="replace")
        )

        if fields.get("service") != service:
            raise ValueError(f"Service mismatch in {filename}")
        if fields.get("type", fault).lower() != fault:
            raise ValueError(f"Fault type mismatch in {filename}")

        start = int(float(fields["start_unix"]))
        end = int(float(fields["end_unix"]))
        filename_id = int(repetition_text)
        if campaign == "failure":
            try:
                injection_id = int(fields["id"])
            except (KeyError, ValueError):
                raise ValueError(f"Missing or invalid injection ID in {filename}")
            if injection_id != filename_id:
                raise ValueError(
                    f"Filename ID {filename_id} does not match "
                    f"record ID {injection_id} in {filename}"
                )
            repetition = None  # Assigned from the service-specific ID range below.
        else:
            repetition = filename_id
            injection_id = fields.get("id", "")

        if service not in LABEL_MAP:
            raise ValueError(f"Unknown root-cause service: {service}")
        if fault not in FAULT_MAP:
            raise ValueError(f"Unknown fault type: {fault}")
        if end <= start:
            raise ValueError(f"Invalid injection interval: {filename}")

        records.append({
            "case_id": f"{campaign}:{filename}",
            "campaign": campaign,
            "source_archive": archive_name,
            "case_file": filename,
            "root_cause": service,
            "label": LABEL_MAP[service],
            "fault_type": fault,
            "fault_type_label": FAULT_MAP[fault],
            "repetition": repetition,
            "injection_id": injection_id,
            "start": start,
            "end": end,
            "duration": end - start,
        })

    if campaign == "failure":
        expected_ranges = {
            "checkoutservice": range(1, 21),
            "currencyservice": range(21, 41),
            "emailservice": range(41, 61),
            "productcatalogservice": range(61, 81),
            "recommendationservice": range(81, 101),
        }

        all_ids = [row["injection_id"] for row in records]
        if len(all_ids) != 100 or set(all_ids) != set(range(1, 101)):
            raise ValueError(
                f"Failure injection IDs must cover 1-100 exactly; "
                f"found {sorted(all_ids)}"
            )

        for service, expected_range in expected_ranges.items():
            service_records = [
                row for row in records if row["root_cause"] == service
            ]
            expected_ids = set(expected_range)
            actual_ids = {row["injection_id"] for row in service_records}
            if actual_ids != expected_ids:
                raise ValueError(
                    f"{service}: expected IDs {sorted(expected_ids)}, "
                    f"found {sorted(actual_ids)}"
                )

            offset = expected_range.start - 1
            for row in service_records:
                row["repetition"] = row["injection_id"] - offset

    records.sort(key=lambda row: (row["start"], row["case_file"]))

    if len({row["case_id"] for row in records}) != len(records):
        raise ValueError(f"{campaign}: duplicate case IDs.")

    for previous, current in zip(records, records[1:]):
        if previous["end"] > current["start"]:
            raise ValueError(
                f"{campaign}: overlapping injections: "
                f"{previous['case_file']} / {current['case_file']}"
            )

    return records


def inventory_metrics(z: ZipFile, data_root: str):
    prefix = data_root + "/data/metrics/"
    result = []

    for info in z.infolist():
        if info.is_dir() or not info.filename.startswith(prefix):
            continue
        bounds = parse_window(info.filename)
        if bounds:
            result.append((bounds[0], bounds[1], info))

    result.sort(key=lambda item: item[0])

    starts = [item[0] for item in result]
    if len(starts) != len(set(starts)):
        raise ValueError(f"Duplicate metric-window start times: {data_root}")

    return result


def build_case_tensor(
    z: ZipFile,
    record: dict,
    metric_files: list,
    cache: OrderedDict,
):
    """Build one [120, 11, 5] case window from the metrics JSON files."""
    start = record["start"] - BEFORE
    end = record["start"] + AFTER
    expected = set(range(start, end))

    start_dt = datetime.fromtimestamp(
        start, timezone.utc
    ).replace(tzinfo=None)
    end_dt = datetime.fromtimestamp(
        end, timezone.utc
    ).replace(tzinfo=None)

    selected = [
        (ws, we, info)
        for ws, we, info in metric_files
        if ws < end_dt and we > start_dt
    ]

    if not selected:
        raise ValueError(f"{record['case_file']}: no matching metric files.")

    x = np.full((SEQ_LEN, len(NODES), len(CHANNELS)),
                np.nan, dtype=np.float32)
    present = np.zeros((SEQ_LEN, len(SERVICES), len(CHANNELS)),
                       dtype=np.bool_)

    required_keys = [
        f"{service}_{channel}"
        for service in SERVICES
        for channel in CHANNELS
    ]

    for _, _, info in selected:
        name = info.filename

        if name in cache:
            obj = cache[name]
            cache.move_to_end(name)
        else:
            obj = json.loads(z.read(info))
            cache[name] = obj
            while len(cache) > 6:
                cache.popitem(last=False)

        missing_keys = [key for key in required_keys if key not in obj]
        if missing_keys:
            raise ValueError(
                f"{name}: missing required metrics: {missing_keys[:10]}"
            )

        for ni, service in enumerate(SERVICES):
            for fi, channel in enumerate(CHANNELS):
                key = f"{service}_{channel}"
                for point in obj[key]:
                    if not isinstance(point, (list, tuple)) or len(point) < 2:
                        raise ValueError(f"{name}: malformed point in {key}.")

                    timestamp = float(point[0])
                    second = int(round(timestamp))
                    if abs(timestamp - second) > 1e-4:
                        raise ValueError(
                            f"{name}: non-integer sampling timestamp in {key}."
                        )
                    if second not in expected:
                        continue

                    ti = second - start
                    if present[ti, ni, fi]:
                        raise ValueError(
                            f"{record['case_file']}: duplicate sample "
                            f"for {service}/{channel} at {second}."
                        )

                    present[ti, ni, fi] = True
                    x[ti, ni, fi] = to_float(point[1])

    if not present.all():
        missing = int((~present).sum())
        raise ValueError(
            f"{record['case_file']}: missing {missing} metric timestamps."
        )

    # Redis is structurally unavailable in these archives. Keep NaN in raw
    # data and False in the observation mask; do not manufacture zero values.
    node_index = NODES.index("redis-cart")
    if np.isfinite(x[:, node_index, :]).any():
        raise ValueError("Unexpected Redis metric values.")

    finite_fraction = float(np.isfinite(x[:, :len(SERVICES), :]).mean())

    metadata = {
        **{
            key: value
            for key, value in record.items()
            if key not in {"start", "end", "duration"}
        },
        "injection_start_epoch_s": record["start"],
        "injection_end_epoch_s": record["end"],
        "injection_duration_seconds": record["duration"],
        "window_start_epoch_s": start,
        "window_end_epoch_s": end - 1,
        "observed_value_fraction": finite_fraction,
        "duration_over_900_seconds": record["duration"] > 900,
        # The README reports 50 silent anomaly injections but does not
        # enumerate their identities. Do not arbitrarily exclude cases.
        "signal_status": "not_individually_assessed",
    }

    return x, metadata, len(selected)


def load_graph(path: Path):
    graph = json.loads(path.read_text(encoding="utf-8"))
    graph_nodes = {node["id"]: node for node in graph.get("nodes", [])}

    if set(graph_nodes) != set(NODES) or len(graph_nodes) != 11:
        raise ValueError("Source graph does not match the 11-node project graph.")
    if len(graph.get("edges", [])) != 15:
        raise ValueError("Expected exactly 15 graph edges.")

    node_index = {name: i for i, name in enumerate(NODES)}
    adjacency = np.zeros((11, 11), dtype=np.float32)
    edge_pairs = []

    for edge in graph["edges"]:
        source, target = edge["source"], edge["target"]
        if source not in node_index or target not in node_index:
            raise ValueError(f"Unknown graph edge: {edge}")
        if adjacency[node_index[source], node_index[target]] != 0:
            raise ValueError(f"Duplicate graph edge: {edge}")

        adjacency[node_index[source], node_index[target]] = 1.0
        edge_pairs.append((source, target))

    if not any(source == "cartservice" and target == "redis-cart"
               for source, target in edge_pairs):
        raise ValueError("Expected cartservice -> redis-cart graph edge.")

    edge_index = np.asarray(
        [
            [node_index[source] for source, _ in edge_pairs],
            [node_index[target] for _, target in edge_pairs],
        ],
        dtype=np.int64,
    )

    graph_output = {
        "metadata": graph.get("metadata", {}),
        "nodes": [
            {
                "index": i,
                "id": node,
                "type": graph_nodes[node]["type"],
            }
            for i, node in enumerate(NODES)
        ],
        "edges": graph["edges"],
        "directed": True,
        "node_order": NODES,
    }

    return adjacency, edge_index, graph_output


def validate_counts(records: list[dict], campaign: str):
    services = Counter(row["root_cause"] for row in records)
    faults = Counter(row["fault_type"] for row in records)
    pairs = Counter(
        (row["root_cause"], row["fault_type"]) for row in records
    )

    if campaign == "anomaly":
        if len(records) != 300:
            raise ValueError(f"Expected 300 anomaly records, got {len(records)}.")
        if services != Counter({service: 60 for service in ROOT_CAUSES}):
            raise ValueError(f"Unexpected anomaly service counts: {services}")
        if faults != Counter({fault: 50 for fault in FAULT_TYPES[:-1]}):
            raise ValueError(f"Unexpected anomaly fault counts: {faults}")
        if any(pairs[(service, fault)] != 10
               for service in ROOT_CAUSES
               for fault in FAULT_TYPES[:-1]):
            raise ValueError("Anomaly service/fault groups must have 10 each.")
        if any(row["repetition"] not in range(1, 11) for row in records):
            raise ValueError("Anomaly repetitions must be 1 through 10.")

    elif campaign == "failure":
        if len(records) != 100:
            raise ValueError(f"Expected 100 failure records, got {len(records)}.")
        if services != Counter({service: 20 for service in ROOT_CAUSES}):
            raise ValueError(f"Unexpected failure service counts: {services}")
        if faults != Counter({"failure": 100}):
            raise ValueError(f"Unexpected failure fault counts: {faults}")
        if any(row["repetition"] not in range(1, 21) for row in records):
            raise ValueError("Failure repetitions must be 1 through 20.")


def write_csv(path: Path, rows: list[dict], fields: list[str]):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def process_campaign(
    root: Path,
    campaign: str,
    archive_name: str,
    data_root: str,
    injection_marker: str,
):
    archive_path = root / archive_name
    if not archive_path.is_file():
        raise FileNotFoundError(archive_path)

    print(f"\nReading {campaign} archive: {archive_name}")

    with ZipFile(archive_path) as z:
        bad_member = z.testzip()
        if bad_member is not None:
            raise ValueError(f"ZIP CRC failure: {bad_member}")

        records = parse_injections(z, campaign, archive_name)
        validate_counts(records, campaign)

        metric_files = inventory_metrics(z, data_root)
        expected_metric_count = 2321 if campaign == "anomaly" else 544
        if len(metric_files) != expected_metric_count:
            raise ValueError(
                f"{campaign}: expected {expected_metric_count} metric files, "
                f"found {len(metric_files)}."
            )

        cache = OrderedDict()
        sequences = []
        manifest = []
        selected_file_counts = Counter()

        for number, record in enumerate(records, 1):
            x, metadata, selected_count = build_case_tensor(
                z, record, metric_files, cache
            )
            sequences.append(x)
            manifest.append(metadata)
            selected_file_counts[selected_count] += 1

            if number % 50 == 0 or number == len(records):
                print(f"  Processed {number}/{len(records)} cases")

    raw = np.stack(sequences).astype(np.float32, copy=False)
    labels = np.asarray(
        [row["label"] for row in manifest], dtype=np.int64
    )
    fault_labels = np.asarray(
        [row["fault_type_label"] for row in manifest], dtype=np.int64
    )

    if raw.shape != (len(records), 120, 11, 5):
        raise ValueError(f"Unexpected {campaign} raw shape: {raw.shape}")

    observation_mask = np.isfinite(raw)
    feature_mask = np.ones((11, 5), dtype=np.bool_)
    feature_mask[10, :] = False

    if np.any(observation_mask & ~feature_mask[None, None, :, :]):
        raise ValueError("Unavailable Redis channels are marked observed.")

    if not np.array_equal(observation_mask, np.isfinite(raw)):
        raise ValueError("Observation mask does not match raw finite values.")

    unique_hashes = [
        fingerprint(raw[i, :, :10, :])
        for i in range(len(raw))
    ]
    duplicate_hashes = len(unique_hashes) - len(set(unique_hashes))
    if duplicate_hashes:
        raise ValueError(
            f"{campaign}: found {duplicate_hashes} duplicate case windows."
        )

    for row, array in zip(manifest, raw):
        row["observed_value_fraction"] = float(
            np.isfinite(array[:, :10, :]).mean()
        )

    print(f"{campaign}: shape={raw.shape}")
    print(f"{campaign}: feature observations={int(observation_mask.sum())}")
    print(f"{campaign}: finite fraction="
          f"{float(np.isfinite(raw[:, :, :10, :]).mean())*100:.4f}%")
    print(f"{campaign}: files used per case={dict(selected_file_counts)}")
    print(f"{campaign}: duplicate fingerprints={duplicate_hashes}")

    return {
        "raw": raw,
        "observation_mask": observation_mask,
        "labels": labels,
        "fault_labels": fault_labels,
        "manifest": manifest,
        "fingerprints": unique_hashes,
        "selected_file_counts": dict(selected_file_counts),
        "source_archive_sha256": sha256_file(archive_path),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive-dir", type=Path, required=True)
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--re2-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(
            f"Output directory already exists; refusing to overwrite: {args.output}"
        )

    anomaly = process_campaign(
        args.archive_dir,
        "anomaly",
        "ob_online_boutique.zip",
        "ob_online_boutique",
        "/injections/",
    )
    failure = process_campaign(
        args.archive_dir,
        "failure",
        "ob_online_boutique_failure.zip",
        "ob_online_boutique_failure/failure",
        "/injections_failures/",
    )

    adjacency, edge_index, graph_output = load_graph(args.graph)

    # Check exact raw-window duplicates against the old RE2 dataset.
    re2_raw = np.load(args.re2_dir / "X_raw.npy", allow_pickle=False)
    if re2_raw.shape != (90, 120, 11, 5):
        raise ValueError(f"Unexpected RE2 raw shape: {re2_raw.shape}")

    re2_hashes = {
        fingerprint(re2_raw[i, :, :10, :])
        for i in range(len(re2_raw))
    }
    new_hashes = (
        anomaly["fingerprints"] + failure["fingerprints"]
    )
    re2_matches = sorted(set(new_hashes) & re2_hashes)

    if re2_matches:
        raise ValueError(
            f"Found {len(re2_matches)} exact duplicates against RE2."
        )

    cross_campaign_duplicates = (
        set(anomaly["fingerprints"]) & set(failure["fingerprints"])
    )
    if cross_campaign_duplicates:
        raise ValueError(
            "Found exact duplicate windows between anomaly and failure campaigns."
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=False, exist_ok=False)

    feature_mask = np.ones((11, 5), dtype=np.bool_)
    feature_mask[10, :] = False

    artifacts = {}

    for campaign, data in (
        ("anomaly", anomaly),
        ("failure", failure),
    ):
        arrays = {
            f"X_raw_{campaign}.npy": data["raw"],
            f"observation_mask_{campaign}.npy": data["observation_mask"],
            f"labels_{campaign}.npy": data["labels"],
            f"fault_type_labels_{campaign}.npy": data["fault_labels"],
        }
        for filename, array in arrays.items():
            path = args.output / filename
            np.save(path, array, allow_pickle=False)
            artifacts[filename] = sha256_file(path)

        write_csv(
            args.output / f"{campaign}_case_manifest.csv",
            data["manifest"],
            MANIFEST_FIELDS,
        )
        artifacts[f"{campaign}_case_manifest.csv"] = sha256_file(
            args.output / f"{campaign}_case_manifest.csv"
        )

    np.save(args.output / "feature_mask.npy", feature_mask, allow_pickle=False)
    np.save(args.output / "adjacency.npy", adjacency, allow_pickle=False)
    np.save(args.output / "edge_index.npy", edge_index, allow_pickle=False)

    (args.output / "graph.json").write_text(
        json.dumps(graph_output, indent=2),
        encoding="utf-8",
    )

    combined_manifest = anomaly["manifest"] + failure["manifest"]
    write_csv(
        args.output / "case_manifest.csv",
        combined_manifest,
        MANIFEST_FIELDS,
    )

    for name in (
        "feature_mask.npy", "adjacency.npy", "edge_index.npy",
        "graph.json", "case_manifest.csv",
    ):
        artifacts[name] = sha256_file(args.output / name)

    summary = {
        "status": "RAW_DATA_PREPARATION_PASSED",
        "dataset": "Online Boutique 2026",
        "source": "Zenodo record 22942816",
        "source_archives": {
            "anomaly": {
                "file": "ob_online_boutique.zip",
                "sha256": anomaly["source_archive_sha256"],
                "case_count": int(len(anomaly["labels"])),
            },
            "failure": {
                "file": "ob_online_boutique_failure.zip",
                "sha256": failure["source_archive_sha256"],
                "case_count": int(len(failure["labels"])),
            },
        },
        "case_count": 400,
        "campaigns_kept_separate": True,
        "campaign_summaries": {
            "anomaly": {
                "case_count": 300,
                "root_cause_counts": dict(
                    Counter(row["root_cause"] for row in anomaly["manifest"])
                ),
                "fault_type_counts": dict(
                    Counter(row["fault_type"] for row in anomaly["manifest"])
                ),
                "selected_metric_files_per_case": anomaly["selected_file_counts"],
                "mean_observed_fraction": float(
                    anomaly["observation_mask"][:, :, :10, :].mean()
                ),
                "unique_case_fingerprints": len(set(anomaly["fingerprints"])),
            },
            "failure": {
                "case_count": 100,
                "root_cause_counts": dict(
                    Counter(row["root_cause"] for row in failure["manifest"])
                ),
                "fault_type_counts": dict(
                    Counter(row["fault_type"] for row in failure["manifest"])
                ),
                "selected_metric_files_per_case": failure["selected_file_counts"],
                "mean_observed_fraction": float(
                    failure["observation_mask"][:, :, :10, :].mean()
                ),
                "unique_case_fingerprints": len(set(failure["fingerprints"])),
            },
        },
        "tensor_contract": {
            "shape_per_campaign": "[cases, 120, 11, 5]",
            "dtype": "float32",
            "channel_order": CHANNELS,
            "node_order": NODES,
            "feature_mask_shape": [11, 5],
            "redis_cart_available": False,
            "redis_cart_feature_mask": [False] * 5,
            "observation_mask": "True for finite source telemetry values only",
            "raw_values_converted": False,
            "window": {
                "before_injection_seconds": BEFORE,
                "from_injection_seconds": AFTER,
                "length": SEQ_LEN,
                "range": "injection-60s through injection+59s",
                "sampling_interval_seconds": 1,
            },
        },
        "labels": {
            "root_cause": LABEL_MAP,
            "fault_type": FAULT_MAP,
        },
        "duplicate_audit": {
            "within_anomaly": 0,
            "within_failure": 0,
            "between_campaigns": len(cross_campaign_duplicates),
            "exact_matches_against_re2": len(re2_matches),
        },
        "silent_anomaly_cases": {
            "author_reported_count": 50,
            "individual_case_ids_published_in_readme": False,
            "excluded_automatically": 0,
            "case_status": "not_individually_assessed",
            "warning": (
                "Do not claim 350 individually verified usable cases. "
                "The 50 silent anomaly case identities remain unresolved."
            ),
        },
        "preprocessing": {
            "folds_created": False,
            "normalization_applied": False,
            "reason": (
                "Preserve raw values. Fit imputation and normalization "
                "statistics inside each campaign's training folds only."
            ),
        },
        "re2_original_data_modified": False,
        "training_started": False,
        "artifacts_sha256": artifacts,
    }

    summary_path = args.output / "preparation_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    # Reload all arrays and manifests from disk for a final validation.
    for campaign, expected_count in (("anomaly", 300), ("failure", 100)):
        raw = np.load(
            args.output / f"X_raw_{campaign}.npy", allow_pickle=False
        )
        mask = np.load(
            args.output / f"observation_mask_{campaign}.npy",
            allow_pickle=False,
        )
        labels = np.load(
            args.output / f"labels_{campaign}.npy", allow_pickle=False
        )
        fault_labels = np.load(
            args.output / f"fault_type_labels_{campaign}.npy",
            allow_pickle=False,
        )

        if raw.shape != (expected_count, 120, 11, 5):
            raise ValueError(f"Saved {campaign} tensor shape mismatch.")
        if mask.shape != raw.shape or mask.dtype != np.bool_:
            raise ValueError(f"Saved {campaign} observation mask mismatch.")
        if not np.array_equal(mask, np.isfinite(raw)):
            raise ValueError(f"Saved {campaign} mask does not match raw data.")
        if labels.shape != (expected_count,):
            raise ValueError(f"Saved {campaign} label shape mismatch.")
        if fault_labels.shape != (expected_count,):
            raise ValueError(f"Saved {campaign} fault label shape mismatch.")
        if np.isfinite(raw[:, :, 10, :]).any():
            raise ValueError(f"Saved {campaign} Redis data are not all missing.")

    summary["status"] = "RAW_DATA_PREPARATION_PASSED"
    summary["saved_artifacts_reloaded_and_validated"] = True
    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n========== PREPARATION PASSED ==========")
    print("Output:", args.output.resolve())
    print("Anomaly cases:", len(anomaly["labels"]))
    print("Failure cases:", len(failure["labels"]))
    print("Total cases:", len(combined_manifest))
    print("Exact duplicates within campaigns: 0")
    print("Exact duplicates between campaigns: 0")
    print("Exact duplicates against RE2: 0")
    print("Nodes:", len(NODES))
    print("Edges:", edge_index.shape[1])
    print("Features:", len(CHANNELS))
    print("Redis observations: 0 (correctly masked)")
    print("Author-reported silent anomaly cases: 50, identities unresolved")
    print("Training started: no")
    print("Summary:", summary_path)


if __name__ == "__main__":
    main()
