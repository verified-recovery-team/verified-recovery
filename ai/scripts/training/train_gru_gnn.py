#!/usr/bin/env python3
"""Leakage-aware nested repetition-CV training for the Verified Recovery GRU-GNN.

The three prepared outer folds leave one complete RCAEval repetition out.
Within each outer-training fold, the two remaining repetitions form a tiny
(two-direction) inner grouped validation procedure used only to choose the
training epoch count. Inner preprocessing is refitted on the inner-training
repetition only. The model is then initialized from scratch and refitted on
all 60 outer-training cases for the selected number of epochs. The untouched
outer test repetition is evaluated once.

No input dataset files are written or modified. All run products are saved
under ai/data/experiments/gru_gnn/ by default (ignored by Git).
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
import hashlib
import json
import platform
import random
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from torch import Tensor, nn

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.models.gru_gnn import (  # noqa: E402
    DEFAULT_NODE_ORDER,
    DEFAULT_ROOT_CAUSE_ORDER,
    GRUGNN,
)

EXPECTED_FAULT_TYPES = ("cpu", "delay", "disk", "loss", "mem", "socket")
EXPECTED_FAULT_MAP = {name: index for index, name in enumerate(EXPECTED_FAULT_TYPES)}
EXPECTED_RAW_SHAPE = (90, 120, 11, 5)
EXPECTED_LABEL_MAP = {
    "checkoutservice": 0,
    "currencyservice": 1,
    "emailservice": 2,
    "productcatalogservice": 3,
    "recommendationservice": 4,
}


@dataclass(frozen=True)
class PreparedDataset:
    root: Path
    summary: dict[str, Any]
    raw: np.ndarray
    observation_mask: np.ndarray
    feature_mask: np.ndarray
    adjacency: np.ndarray
    labels: np.ndarray
    case_manifest: list[dict[str, str]]
    case_index_by_id: dict[str, int]
    label_names: tuple[str, ...]


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def resolve_data_dir(explicit: str | None) -> Path:
    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_absolute():
            path = REPO_ROOT / path
        return path.resolve()

    candidates = sorted(
        path
        for path in (REPO_ROOT / "ai/data/processed/rcaeval_training").glob("*")
        if path.is_dir() and (path / "preparation_summary.json").is_file()
    )
    if not candidates:
        raise FileNotFoundError(
            "No prepared RCAEval run found under "
            "ai/data/processed/rcaeval_training. Pass --data-dir explicitly."
        )
    return candidates[-1].resolve()


def load_prepared_dataset(data_dir: Path) -> PreparedDataset:
    """Load and strongly validate the prepared RE2-OB tensor contract."""
    required = (
        "preparation_summary.json",
        "label_map.json",
        "graph.json",
        "case_manifest.csv",
        "X_raw.npy",
        "observation_mask.npy",
        "feature_mask.npy",
        "adjacency.npy",
        "labels.npy",
    )
    missing = [name for name in required if not (data_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Prepared dataset is incomplete at {data_dir}; missing: {missing}"
        )

    summary = json.loads((data_dir / "preparation_summary.json").read_text())
    label_map = json.loads((data_dir / "label_map.json").read_text())
    graph = json.loads((data_dir / "graph.json").read_text())

    if summary.get("status") != "PREPARATION_PASSED":
        raise ValueError(f"Preparation status is not PASSED: {summary.get('status')}")
    if tuple(summary.get("raw_tensor_shape", ())) != EXPECTED_RAW_SHAPE:
        raise ValueError(
            f"Unexpected raw_tensor_shape: {summary.get('raw_tensor_shape')}"
        )
    if tuple(summary.get("node_order", ())) != DEFAULT_NODE_ORDER:
        raise ValueError("Prepared node order does not match GRUGNN node order.")
    if summary.get("root_cause_labels") != EXPECTED_LABEL_MAP:
        raise ValueError("Prepared root-cause labels do not match model output order.")
    if label_map.get("root_cause_labels") != EXPECTED_LABEL_MAP:
        raise ValueError("label_map.json root-cause labels differ from expected mapping.")
    if label_map.get("fault_type_labels") != EXPECTED_FAULT_MAP:
        raise ValueError("label_map.json fault-type labels differ from the expected mapping.")
    if summary.get("fault_type_labels") != EXPECTED_FAULT_MAP:
        raise ValueError("preparation_summary.json fault-type labels differ from expected mapping.")

    graph_nodes = tuple(node["id"] for node in sorted(graph["nodes"], key=lambda n: n["index"]))
    if graph_nodes != DEFAULT_NODE_ORDER:
        raise ValueError("graph.json node order does not match GRUGNN.")
    if graph.get("directed") is not True:
        raise ValueError("graph.json must declare a directed dependency graph.")
    if len(graph.get("edges", [])) != 15:
        raise ValueError("Expected 15 directed graph edges.")

    raw = np.load(data_dir / "X_raw.npy", allow_pickle=False)
    mask = np.load(data_dir / "observation_mask.npy", allow_pickle=False)
    feature_mask = np.load(data_dir / "feature_mask.npy", allow_pickle=False)
    adjacency = np.load(data_dir / "adjacency.npy", allow_pickle=False)
    labels = np.load(data_dir / "labels.npy", allow_pickle=False)

    if raw.shape != EXPECTED_RAW_SHAPE or raw.dtype != np.float32:
        raise ValueError(f"Invalid X_raw: shape={raw.shape}, dtype={raw.dtype}")
    if mask.shape != raw.shape or mask.dtype != np.bool_:
        raise ValueError("observation_mask must be bool and match X_raw shape.")
    if feature_mask.shape != (11, 5) or feature_mask.dtype != np.bool_:
        raise ValueError("feature_mask must be bool with shape [11, 5].")
    if adjacency.shape != (11, 11) or adjacency.dtype.kind != "f":
        raise ValueError("adjacency must be a floating-point [11, 11] matrix.")
    if int(np.count_nonzero(adjacency)) != 15:
        raise ValueError("adjacency.npy must contain exactly 15 directed edges.")
    node_to_index = {name: index for index, name in enumerate(DEFAULT_NODE_ORDER)}
    expected_adjacency = np.zeros((11, 11), dtype=np.float32)
    for edge in graph["edges"]:
        try:
            source = node_to_index[edge["source"]]
            target = node_to_index[edge["target"]]
        except KeyError as exc:
            raise ValueError(f"Unknown graph endpoint in graph.json: {edge}") from exc
        expected_adjacency[source, target] = 1.0
    if not np.array_equal(adjacency, expected_adjacency):
        raise ValueError("adjacency.npy does not match the directed edges in graph.json.")
    expected_feature_mask = np.ones((11, 5), dtype=np.bool_)
    expected_feature_mask[10, 2:] = False
    if not np.array_equal(feature_mask, expected_feature_mask):
        raise ValueError("Feature availability mask differs from the verified RE2-OB schema.")
    if int(feature_mask.sum()) != int(summary.get("selected_feature_count", -1)):
        raise ValueError("selected_feature_count does not match feature_mask.npy.")
    if labels.shape != (90,) or labels.dtype.kind not in "iu":
        raise ValueError("labels.npy must be an integer vector of length 90.")
    if not np.array_equal(np.isfinite(raw), mask):
        raise ValueError(
            "Observation mask must exactly identify finite raw telemetry values."
        )
    if np.any(mask & ~feature_mask[None, None, :, :]):
        raise ValueError("Structurally unavailable channels are marked observed.")
    if np.any(np.isfinite(raw) & ~feature_mask[None, None, :, :]):
        raise ValueError("Unsupported feature channels contain finite raw values.")
    if not np.array_equal(labels, np.asarray([int(EXPECTED_LABEL_MAP[r["root_cause"]])
                                               for r in read_csv_rows(data_dir / "case_manifest.csv")],
                                              dtype=np.int64)):
        raise ValueError("labels.npy does not align with case_manifest.csv.")

    manifest = read_csv_rows(data_dir / "case_manifest.csv")
    if len(manifest) != 90:
        raise ValueError(f"Expected 90 manifest rows, found {len(manifest)}.")
    case_ids = [row["case_id"] for row in manifest]
    if len(set(case_ids)) != 90:
        raise ValueError("case_manifest.csv contains duplicate case IDs.")
    case_index_by_id = {case_id: index for index, case_id in enumerate(case_ids)}
    repetition_counts = {"1": 0, "2": 0, "3": 0}
    for index, row in enumerate(manifest):
        root_cause = row.get("root_cause")
        fault_type = row.get("fault_type")
        if root_cause not in EXPECTED_LABEL_MAP or int(row["label"]) != EXPECTED_LABEL_MAP[root_cause]:
            raise ValueError(f"Manifest root-cause label mismatch in row {index}: {row}")
        if fault_type not in EXPECTED_FAULT_MAP or int(row["fault_type_label"]) != EXPECTED_FAULT_MAP[fault_type]:
            raise ValueError(f"Manifest fault-type label mismatch in row {index}: {row}")
        repetition = row.get("repetition")
        if repetition not in repetition_counts:
            raise ValueError(f"Unexpected repetition in manifest row {index}: {repetition}")
        repetition_counts[repetition] += 1
    if repetition_counts != {"1": 30, "2": 30, "3": 30}:
        raise ValueError(f"Unexpected repetition distribution: {repetition_counts}")
    fault_counts = Counter(row["fault_type"] for row in manifest)
    expected_fault_counts = {fault: 15 for fault in EXPECTED_FAULT_TYPES}
    if dict(fault_counts) != expected_fault_counts:
        raise ValueError(f"Unexpected fault-type distribution: {dict(fault_counts)}")
    pair_counts = Counter((row["root_cause"], row["fault_type"]) for row in manifest)
    expected_pair_counts = {
        (root_cause, fault): 3
        for root_cause in DEFAULT_ROOT_CAUSE_ORDER
        for fault in EXPECTED_FAULT_TYPES
    }
    if dict(pair_counts) != expected_pair_counts:
        raise ValueError("Each root-cause/fault-type pair must have exactly three repetitions.")

    expected_root_counts = np.bincount(labels, minlength=5).tolist()
    if expected_root_counts != [18, 18, 18, 18, 18]:
        raise ValueError(f"Unexpected root-cause label distribution: {expected_root_counts}")

    return PreparedDataset(
        root=data_dir,
        summary=summary,
        raw=raw,
        observation_mask=mask,
        feature_mask=feature_mask,
        adjacency=adjacency.astype(np.float32, copy=False),
        labels=labels.astype(np.int64, copy=False),
        case_manifest=manifest,
        case_index_by_id=case_index_by_id,
        label_names=DEFAULT_ROOT_CAUSE_ORDER,
    )


def validate_outer_fold(data: PreparedDataset, fold_number: int) -> dict[str, Any]:
    fold_dir = data.root / f"fold_{fold_number}"
    required = (
        "X_train.npy", "X_test.npy", "y_train.npy", "y_test.npy",
        "observation_mask_train.npy", "observation_mask_test.npy",
        "train_cases.csv", "test_cases.csv", "normalization.json",
    )
    missing = [name for name in required if not (fold_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Fold {fold_number} is incomplete: {missing}")

    train_x = np.load(fold_dir / "X_train.npy", allow_pickle=False)
    test_x = np.load(fold_dir / "X_test.npy", allow_pickle=False)
    train_y = np.load(fold_dir / "y_train.npy", allow_pickle=False)
    test_y = np.load(fold_dir / "y_test.npy", allow_pickle=False)
    train_mask = np.load(fold_dir / "observation_mask_train.npy", allow_pickle=False)
    test_mask = np.load(fold_dir / "observation_mask_test.npy", allow_pickle=False)
    train_rows = read_csv_rows(fold_dir / "train_cases.csv")
    test_rows = read_csv_rows(fold_dir / "test_cases.csv")
    normalization = json.loads((fold_dir / "normalization.json").read_text())

    if train_x.shape != (60, 120, 11, 5) or test_x.shape != (30, 120, 11, 5):
        raise ValueError(
            f"Fold {fold_number} has unexpected tensor shapes: "
            f"train={train_x.shape}, test={test_x.shape}"
        )
    if train_mask.shape != train_x.shape or test_mask.shape != test_x.shape:
        raise ValueError(f"Fold {fold_number} observation masks have invalid shapes.")
    if train_mask.dtype != np.bool_ or test_mask.dtype != np.bool_:
        raise ValueError(f"Fold {fold_number} observation masks must be bool.")
    if not np.isfinite(train_x).all() or not np.isfinite(test_x).all():
        raise ValueError(f"Fold {fold_number} normalized tensors contain NaN/Inf.")
    if train_y.shape != (60,) or test_y.shape != (30,):
        raise ValueError(f"Fold {fold_number} label vector has invalid shape.")
    if np.bincount(train_y, minlength=5).tolist() != [12] * 5:
        raise ValueError(f"Fold {fold_number} training labels are not balanced.")
    if np.bincount(test_y, minlength=5).tolist() != [6] * 5:
        raise ValueError(f"Fold {fold_number} test labels are not balanced.")
    if len(train_rows) != 60 or len(test_rows) != 30:
        raise ValueError(f"Fold {fold_number} case CSVs have incorrect row counts.")

    train_ids = [row["case_id"] for row in train_rows]
    test_ids = [row["case_id"] for row in test_rows]
    if len(set(train_ids)) != 60 or len(set(test_ids)) != 30:
        raise ValueError(f"Fold {fold_number} case IDs are duplicated.")
    if set(train_ids) & set(test_ids):
        raise ValueError(f"Fold {fold_number} train/test IDs overlap.")
    if set(train_ids) | set(test_ids) != set(data.case_index_by_id):
        raise ValueError(f"Fold {fold_number} does not partition all 90 cases.")
    if [int(row["label"]) for row in train_rows] != train_y.tolist():
        raise ValueError(f"Fold {fold_number} training labels do not align with case CSV.")
    if [int(row["label"]) for row in test_rows] != test_y.tolist():
        raise ValueError(f"Fold {fold_number} test labels do not align with case CSV.")

    train_global_indices = [data.case_index_by_id[case_id] for case_id in train_ids]
    test_global_indices = [data.case_index_by_id[case_id] for case_id in test_ids]
    if not np.array_equal(train_mask, data.observation_mask[train_global_indices]):
        raise ValueError(f"Fold {fold_number} training mask does not align with raw observations.")
    if not np.array_equal(test_mask, data.observation_mask[test_global_indices]):
        raise ValueError(f"Fold {fold_number} test mask does not align with raw observations.")
    unsupported = ~data.feature_mask
    if np.any(train_x[:, :, unsupported] != 0.0) or np.any(test_x[:, :, unsupported] != 0.0):
        raise ValueError(f"Fold {fold_number} unsupported normalized channels must be zero.")

    expected_held_out = str(fold_number)
    if {row["repetition"] for row in test_rows} != {expected_held_out}:
        raise ValueError(f"Fold {fold_number} is not holding out repetition {fold_number}.")
    train_repetitions = {row["repetition"] for row in train_rows}
    expected_train_repetitions = {"1", "2", "3"} - {expected_held_out}
    if train_repetitions != expected_train_repetitions:
        raise ValueError(f"Fold {fold_number} train repetitions are invalid.")
    if normalization.get("training_cases_only") is not True:
        raise ValueError(f"Fold {fold_number} normalization was not training-only.")
    if int(normalization.get("held_out_repetition", -1)) != fold_number:
        raise ValueError(f"Fold {fold_number} normalization metadata mismatch.")
    for key in ("training_medians", "means", "scales"):
        values = np.asarray(normalization.get(key), dtype=np.float64)
        if values.shape != (11, 5) or not np.isfinite(values).all():
            raise ValueError(f"Fold {fold_number} normalization field {key} is invalid.")
    if np.any(np.asarray(normalization["scales"], dtype=np.float64) <= 0):
        raise ValueError(f"Fold {fold_number} normalization scales must be positive.")

    return {
        "fold_dir": fold_dir,
        "X_train": train_x,
        "X_test": test_x,
        "y_train": train_y.astype(np.int64, copy=False),
        "y_test": test_y.astype(np.int64, copy=False),
        "mask_train": train_mask,
        "mask_test": test_mask,
        "train_rows": train_rows,
        "test_rows": test_rows,
        "normalization": normalization,
        "train_repetitions": sorted((int(rep) for rep in train_repetitions)),
        "test_repetition": fold_number,
    }


def prepare_inner_split(
    raw: np.ndarray,
    observation_mask: np.ndarray,
    feature_mask: np.ndarray,
    labels: np.ndarray,
    train_indices: Sequence[int],
    validation_indices: Sequence[int],
) -> dict[str, Any]:
    """Impute and normalize an inner split using inner-training cases only.

    This deliberately recomputes stats from X_raw rather than slicing the
    already outer-normalized fold arrays. It prevents inner-validation cases
    from contributing to medians, means, or standard deviations.
    """
    train_idx = np.asarray(train_indices, dtype=np.int64)
    val_idx = np.asarray(validation_indices, dtype=np.int64)
    if train_idx.size == 0 or val_idx.size == 0:
        raise ValueError("Inner train and validation splits must both be non-empty.")
    if np.intersect1d(train_idx, val_idx).size:
        raise ValueError("Inner train and validation indices overlap.")
    if np.any(train_idx < 0) or np.any(val_idx < 0):
        raise ValueError("Inner split indices must be non-negative.")
    if np.any(train_idx >= raw.shape[0]) or np.any(val_idx >= raw.shape[0]):
        raise ValueError("Inner split index is outside raw dataset.")

    selected_indices = np.concatenate((train_idx, val_idx))
    n_train = train_idx.size
    filled = np.asarray(raw[selected_indices], dtype=np.float32).copy()
    train_case_raw = raw[train_idx]
    node_count, feature_count = feature_mask.shape
    if filled.ndim != 4 or filled.shape[2:] != (node_count, feature_count):
        raise ValueError("Raw tensor and feature mask dimensions are inconsistent.")

    medians = np.zeros((node_count, feature_count), dtype=np.float64)
    time_axis = np.arange(filled.shape[1], dtype=np.float64)

    for node_idx in range(node_count):
        for feature_idx in range(feature_count):
            if not feature_mask[node_idx, feature_idx]:
                filled[:, :, node_idx, feature_idx] = 0.0
                continue

            train_values = np.asarray(
                train_case_raw[:, :, node_idx, feature_idx], dtype=np.float64
            )
            finite_train = train_values[np.isfinite(train_values)]
            if finite_train.size == 0:
                raise ValueError(
                    "No observed training values for node/feature "
                    f"({node_idx}, {feature_idx}); cannot impute safely."
                )
            medians[node_idx, feature_idx] = float(np.median(finite_train))

            for case_idx in range(filled.shape[0]):
                series = filled[case_idx, :, node_idx, feature_idx]
                valid = np.isfinite(series)
                if not valid.any():
                    series[:] = medians[node_idx, feature_idx]
                elif not valid.all():
                    series[:] = np.interp(
                        time_axis,
                        time_axis[valid],
                        series[valid].astype(np.float64),
                    ).astype(np.float32)

    means = np.zeros((node_count, feature_count), dtype=np.float64)
    scales = np.ones((node_count, feature_count), dtype=np.float64)
    for node_idx in range(node_count):
        for feature_idx in range(feature_count):
            if not feature_mask[node_idx, feature_idx]:
                continue
            values = filled[:n_train, :, node_idx, feature_idx].astype(np.float64)
            means[node_idx, feature_idx] = float(values.mean())
            std = float(values.std())
            scales[node_idx, feature_idx] = std if std > 1e-8 else 1.0

    normalized = (filled - means[None, None, :, :]) / scales[None, None, :, :]
    normalized[:, :, ~feature_mask] = 0.0
    normalized = normalized.astype(np.float32, copy=False)
    if not np.isfinite(normalized).all():
        raise ValueError("Inner preprocessing produced non-finite values.")

    selected_mask = observation_mask[selected_indices]
    return {
        "X_train": np.ascontiguousarray(normalized[:n_train]),
        "X_validation": np.ascontiguousarray(normalized[n_train:]),
        "mask_train": np.ascontiguousarray(selected_mask[:n_train]),
        "mask_validation": np.ascontiguousarray(selected_mask[n_train:]),
        "y_train": np.asarray(labels[train_idx], dtype=np.int64),
        "y_validation": np.asarray(labels[val_idx], dtype=np.int64),
        "medians": medians,
        "means": means,
        "scales": scales,
        "train_indices": train_idx,
        "validation_indices": val_idx,
    }


def seed_everything(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def make_model(adjacency: np.ndarray, args: argparse.Namespace) -> GRUGNN:
    return GRUGNN(
        adjacency=torch.from_numpy(np.asarray(adjacency, dtype=np.float32)),
        input_channels=10,
        hidden_channels=args.hidden_channels,
        num_classes=5,
        dropout=args.dropout,
        num_graph_layers=args.graph_layers,
    )


def to_device_arrays(
    x: np.ndarray, mask: np.ndarray, y: np.ndarray, device: torch.device
) -> tuple[Tensor, Tensor, Tensor]:
    return (
        torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(device),
        torch.from_numpy(np.ascontiguousarray(mask, dtype=np.bool_)).to(device),
        torch.from_numpy(np.ascontiguousarray(y, dtype=np.int64)).to(device),
    )


def evaluate_loss(
    model: GRUGNN,
    x: Tensor,
    mask: Tensor,
    labels: Tensor,
    batch_size: int,
) -> float:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    loss_total = 0.0
    count = 0
    with torch.no_grad():
        for start in range(0, labels.shape[0], batch_size):
            end = min(start + batch_size, labels.shape[0])
            logits = model(x[start:end], mask[start:end])
            loss = criterion(logits, labels[start:end])
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Validation loss became non-finite.")
            size = end - start
            loss_total += float(loss.item()) * size
            count += size
    return loss_total / count


def fit_model(
    adjacency: np.ndarray,
    x_train_np: np.ndarray,
    mask_train_np: np.ndarray,
    y_train_np: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
    seed: int,
    epochs: int,
    x_validation_np: np.ndarray | None = None,
    mask_validation_np: np.ndarray | None = None,
    y_validation_np: np.ndarray | None = None,
) -> tuple[GRUGNN, list[dict[str, float]]]:
    if epochs <= 0:
        raise ValueError("epochs must be positive.")
    if x_train_np.shape[0] != y_train_np.shape[0] or x_train_np.shape != mask_train_np.shape:
        raise ValueError("Training tensor, mask, and label counts do not match.")
    has_validation = x_validation_np is not None
    if has_validation and (
        mask_validation_np is None
        or y_validation_np is None
        or x_validation_np.shape != mask_validation_np.shape
        or x_validation_np.shape[0] != y_validation_np.shape[0]
    ):
        raise ValueError("Validation arrays are incomplete or have incompatible shapes.")

    seed_everything(seed, deterministic=args.deterministic)
    model = make_model(adjacency, args).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()
    x_train, mask_train, y_train = to_device_arrays(
        x_train_np, mask_train_np, y_train_np, device
    )
    if has_validation:
        x_validation, mask_validation, y_validation = to_device_arrays(
            x_validation_np, mask_validation_np, y_validation_np, device
        )
    else:
        x_validation = mask_validation = y_validation = None

    permutation_generator = torch.Generator(device="cpu")
    permutation_generator.manual_seed(seed + 17)
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        permutation = torch.randperm(y_train.shape[0], generator=permutation_generator)
        weighted_loss = 0.0
        samples_seen = 0

        for start in range(0, y_train.shape[0], args.batch_size):
            indices_cpu = permutation[start:start + args.batch_size]
            indices = indices_cpu.to(device)
            batch_x = x_train.index_select(0, indices)
            batch_mask = mask_train.index_select(0, indices)
            batch_y = y_train.index_select(0, indices)

            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x, batch_mask)
            loss = criterion(logits, batch_y)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"Training loss became non-finite at epoch {epoch}.")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            if not bool(torch.isfinite(grad_norm)):
                raise FloatingPointError(f"Gradient norm became non-finite at epoch {epoch}.")
            optimizer.step()

            size = batch_y.shape[0]
            weighted_loss += float(loss.detach().item()) * size
            samples_seen += size

        row = {
            "epoch": float(epoch),
            "train_loss": weighted_loss / samples_seen,
        }
        if has_validation:
            row["validation_loss"] = evaluate_loss(
                model, x_validation, mask_validation, y_validation, args.batch_size
            )
        history.append(row)

    return model, history


def classification_metrics(
    y_true: Sequence[int], logits: np.ndarray, class_names: Sequence[str]
) -> dict[str, Any]:
    truth = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(logits, dtype=np.float64)
    n_classes = len(class_names)
    if scores.shape != (truth.size, n_classes):
        raise ValueError("Logit shape does not match labels/classes.")
    if truth.size == 0 or not np.isfinite(scores).all():
        raise ValueError("Metrics require non-empty data and finite logits.")
    if np.any((truth < 0) | (truth >= n_classes)):
        raise ValueError("Labels are outside the configured class range.")

    # Stable sorting means ties are resolved by the canonical class index.
    ranked = np.argsort(-scores, axis=1, kind="stable")
    predicted = ranked[:, 0]
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    for actual, guess in zip(truth, predicted):
        matrix[int(actual), int(guess)] += 1

    per_class: dict[str, dict[str, float | int]] = {}
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    for index, name in enumerate(class_names):
        tp = int(matrix[index, index])
        fp = int(matrix[:, index].sum() - tp)
        fn = int(matrix[index, :].sum() - tp)
        support = int(matrix[index, :].sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    true_ranks = np.argmax(ranked == truth[:, None], axis=1) + 1
    return {
        "n_cases": int(truth.size),
        "accuracy_top1": float(np.mean(predicted == truth)),
        "accuracy_top3": float(np.mean(np.any(ranked[:, :min(3, n_classes)] == truth[:, None], axis=1))),
        "mean_reciprocal_rank": float(np.mean(1.0 / true_ranks)),
        "mean_true_class_rank": float(np.mean(true_ranks)),
        "macro_precision": float(np.mean(precisions)),
        "macro_recall": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
        "per_class": per_class,
        "confusion_matrix_rows_true_cols_predicted": matrix.tolist(),
        "class_order": list(class_names),
    }


def save_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_fold_predictions(
    path: Path,
    fold_number: int,
    rows: Sequence[dict[str, str]],
    y_true: np.ndarray,
    logits: np.ndarray,
    class_names: Sequence[str],
) -> list[dict[str, Any]]:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    probabilities = exp / exp.sum(axis=1, keepdims=True)
    ranked = np.argsort(-logits, axis=1, kind="stable")
    output_rows: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        true_index = int(y_true[i])
        predicted_index = int(ranked[i, 0])
        true_rank = int(np.flatnonzero(ranked[i] == true_index)[0] + 1)
        record: dict[str, Any] = {
            "case_id": row["case_id"],
            "fold": fold_number,
            "repetition": row["repetition"],
            "true_index": true_index,
            "true_class": class_names[true_index],
            "predicted_index": predicted_index,
            "predicted_class": class_names[predicted_index],
            "correct_top1": int(predicted_index == true_index),
            "true_class_rank": true_rank,
            "ranked_classes": " > ".join(class_names[index] for index in ranked[i]),
        }
        for class_index, name in enumerate(class_names):
            record[f"prob_{name}"] = float(probabilities[i, class_index])
        output_rows.append(record)

    fields = [
        "case_id", "fold", "repetition", "true_index", "true_class",
        "predicted_index", "predicted_class", "correct_top1",
        "true_class_rank", "ranked_classes",
        *[f"prob_{name}" for name in class_names],
    ]
    save_csv(path, fields, output_rows)
    return output_rows


def git_revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def unique_run_dir(output_root: Path) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = output_root / timestamp
    suffix = 1
    while run_dir.exists():
        run_dir = output_root / f"{timestamp}-{suffix:02d}"
        suffix += 1
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def collect_input_hashes(data: PreparedDataset, fold_numbers: Sequence[int]) -> dict[str, str]:
    paths = [
        "preparation_summary.json", "label_map.json", "graph.json",
        "case_manifest.csv", "X_raw.npy", "observation_mask.npy",
        "feature_mask.npy", "adjacency.npy", "labels.npy",
    ]
    for fold_number in fold_numbers:
        folder = Path(f"fold_{fold_number}")
        paths.extend(
            str(folder / name)
            for name in (
                "X_train.npy", "X_test.npy", "y_train.npy", "y_test.npy",
                "observation_mask_train.npy", "observation_mask_test.npy",
                "train_cases.csv", "test_cases.csv", "normalization.json",
            )
        )
    return {relative: sha256_file(data.root / relative) for relative in paths}


def run(args: argparse.Namespace) -> Path | None:
    data_dir = resolve_data_dir(args.data_dir)
    data = load_prepared_dataset(data_dir)
    fold_payloads = {
        fold: validate_outer_fold(data, fold)
        for fold in args.folds
    }

    print(f"Prepared run: {data.root}")
    print(f"Raw dataset shape: {data.raw.shape}")
    print(f"Observation mask true: {int(data.observation_mask.sum())}")
    print(f"Graph: {data.adjacency.shape[0]} nodes, {int(np.count_nonzero(data.adjacency))} directed edges")
    print(f"Outer folds: {args.folds}")
    for fold, info in fold_payloads.items():
        print(
            f"  Fold {fold}: train={len(info['train_rows'])} cases "
            f"(repetitions {info['train_repetitions']}), "
            f"test={len(info['test_rows'])} cases "
            f"(repetition {info['test_repetition']})"
        )

    # Validate the inner grouping and preprocessing before creating run outputs.
    inner_preview: dict[int, list[dict[str, Any]]] = {}
    for fold, info in fold_payloads.items():
        train_rows = info["train_rows"]
        repetitions = info["train_repetitions"]
        if len(repetitions) != 2:
            raise ValueError(f"Fold {fold}: expected two inner repetitions.")
        previews = []
        for validation_rep in repetitions:
            inner_train_rows = [r for r in train_rows if int(r["repetition"]) != validation_rep]
            inner_validation_rows = [r for r in train_rows if int(r["repetition"]) == validation_rep]
            train_indices = [data.case_index_by_id[r["case_id"]] for r in inner_train_rows]
            validation_indices = [data.case_index_by_id[r["case_id"]] for r in inner_validation_rows]
            if len(train_indices) != 30 or len(validation_indices) != 30:
                raise ValueError(f"Fold {fold}: inner split must be 30/30 cases.")
            if [int(r["label"]) for r in inner_train_rows].count(0) != 6:
                raise ValueError(f"Fold {fold}: inner training group is not balanced.")
            prepared = prepare_inner_split(
                data.raw, data.observation_mask, data.feature_mask, data.labels,
                train_indices, validation_indices,
            )
            if not np.isfinite(prepared["X_train"]).all() or not np.isfinite(prepared["X_validation"]).all():
                raise ValueError(f"Fold {fold}: inner preprocessing produced non-finite arrays.")
            if np.bincount(prepared["y_train"], minlength=5).tolist() != [6] * 5:
                raise ValueError(f"Fold {fold}: inner training labels are not balanced.")
            if np.bincount(prepared["y_validation"], minlength=5).tolist() != [6] * 5:
                raise ValueError(f"Fold {fold}: inner validation labels are not balanced.")
            previews.append({
                "train_repetition": sorted({int(r["repetition"]) for r in inner_train_rows}),
                "validation_repetition": validation_rep,
                "train_case_ids": [r["case_id"] for r in inner_train_rows],
                "validation_case_ids": [r["case_id"] for r in inner_validation_rows],
            })
        inner_preview[fold] = previews
        print(f"  Fold {fold}: two inner 30/30 grouped splits validated.")

    if args.dry_run:
        print("DRY RUN PASSED: dataset, outer folds, and inner grouped preprocessing validated.")
        print("No training was run and no output files were written.")
        return None

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this PyTorch environment.")

    torch.set_num_threads(args.threads)
    output_root = Path(args.output_dir).expanduser()
    if not output_root.is_absolute():
        output_root = REPO_ROOT / output_root
    run_dir = unique_run_dir(output_root.resolve())

    config = {
        "arguments": vars(args),
        "model": {
            "class": "GRUGNN",
            "input_channels_after_mask_concat": 10,
            "hidden_channels": args.hidden_channels,
            "num_classes": 5,
            "dropout": args.dropout,
            "graph_layers": args.graph_layers,
            "class_order": list(DEFAULT_ROOT_CAUSE_ORDER),
            "node_order": list(DEFAULT_NODE_ORDER),
        },
        "optimizer": {
            "name": "AdamW",
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "gradient_clip_norm": 1.0,
        },
        "loss": "CrossEntropyLoss on raw logits; unweighted because training labels are balanced",
        "validation_protocol": (
            "For each outer leave-one-repetition-out fold, use both directions of "
            "inner leave-one-of-the-two-training-repetitions-out validation. "
            "Refit inner preprocessing on each inner-training repetition only. "
            "Choose epoch count minimizing mean inner validation loss. Reinitialize "
            "and refit on all 60 outer-training cases, then evaluate the untouched "
            "outer test repetition once."
        ),
        "evaluation_window": "injection-60s through injection+59s; window-based/offline diagnosis",
        "device": str(device),
        "seed": args.seed,
    }
    write_json(run_dir / "run_config.json", config)
    input_hashes = collect_input_hashes(data, args.folds)
    write_json(run_dir / "input_sha256.json", input_hashes)
    write_json(run_dir / "inner_group_splits.json", {
        str(fold): inner_preview[fold] for fold in args.folds
    })

    metadata = {
        "run_started_utc": datetime.now(timezone.utc).isoformat(),
        "repository_revision": git_revision(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "pytorch_version": torch.__version__,
        "device": str(device),
        "cpu_threads": args.threads,
        "prepared_data_dir": str(data.root),
        "prepared_data_status": data.summary.get("status"),
        "case_count": int(data.raw.shape[0]),
        "raw_tensor_shape": list(data.raw.shape),
        "observation_count": int(data.observation_mask.sum()),
        "raw_nan_count": int(np.isnan(data.raw).sum()),
        "folds_requested": args.folds,
        "input_sha256_file": "input_sha256.json",
    }
    write_json(run_dir / "run_metadata.json", metadata)

    all_prediction_rows: list[dict[str, Any]] = []
    all_true: list[int] = []
    all_logits: list[list[float]] = []
    fold_results: dict[str, Any] = {}
    inner_history_rows: list[dict[str, Any]] = []
    selection_rows: list[dict[str, Any]] = []
    outer_history_rows: list[dict[str, Any]] = []

    for fold_number, info in fold_payloads.items():
        print(f"\n========== OUTER FOLD {fold_number} ==========")
        fold_output = run_dir / f"fold_{fold_number}"
        fold_output.mkdir(parents=True, exist_ok=True)

        # Inner validation: each of the two available repetitions serves once
        # as validation; preprocessing uses the other repetition only.
        per_direction_curves: list[list[float]] = []
        inner_details: list[dict[str, Any]] = []
        train_rows = info["train_rows"]
        for direction_index, validation_rep in enumerate(info["train_repetitions"]):
            inner_train_rows = [r for r in train_rows if int(r["repetition"]) != validation_rep]
            inner_validation_rows = [r for r in train_rows if int(r["repetition"]) == validation_rep]
            train_indices = [data.case_index_by_id[r["case_id"]] for r in inner_train_rows]
            validation_indices = [data.case_index_by_id[r["case_id"]] for r in inner_validation_rows]
            inner = prepare_inner_split(
                data.raw, data.observation_mask, data.feature_mask, data.labels,
                train_indices, validation_indices,
            )
            inner_seed = args.seed + fold_number * 10000 + direction_index * 100
            _, history = fit_model(
                data.adjacency,
                inner["X_train"], inner["mask_train"], inner["y_train"],
                args, device, inner_seed, args.max_epochs,
                inner["X_validation"], inner["mask_validation"], inner["y_validation"],
            )
            curve = [row["validation_loss"] for row in history]
            per_direction_curves.append(curve)
            inner_details.append({
                "train_repetition": sorted({int(r["repetition"]) for r in inner_train_rows}),
                "validation_repetition": validation_rep,
                "train_cases": len(inner_train_rows),
                "validation_cases": len(inner_validation_rows),
                "seed": inner_seed,
                "normalization_medians": inner["medians"].tolist(),
                "normalization_means": inner["means"].tolist(),
                "normalization_scales": inner["scales"].tolist(),
            })
            for row in history:
                inner_history_rows.append({
                    "fold": fold_number,
                    "inner_train_repetition": ";".join(str(v) for v in inner_details[-1]["train_repetition"]),
                    "inner_validation_repetition": validation_rep,
                    "seed": inner_seed,
                    **row,
                })
            print(
                f"Inner train rep(s) {inner_details[-1]['train_repetition']} "
                f"/ validate rep {validation_rep}: "
                f"best val loss={min(curve):.5f} at epoch={int(np.argmin(curve) + 1)}"
            )

        curve_matrix = np.asarray(per_direction_curves, dtype=np.float64)
        mean_validation_curve = curve_matrix.mean(axis=0)
        std_validation_curve = curve_matrix.std(axis=0)
        selected_epoch = int(np.argmin(mean_validation_curve) + 1)
        for epoch_index, (mean_loss, std_loss) in enumerate(
            zip(mean_validation_curve, std_validation_curve), start=1
        ):
            selection_rows.append({
                "fold": fold_number,
                "epoch": epoch_index,
                "mean_inner_validation_loss": float(mean_loss),
                "std_inner_validation_loss": float(std_loss),
            })

        selection = {
            "fold": fold_number,
            "outer_test_repetition": fold_number,
            "inner_directions": inner_details,
            "mean_validation_loss_by_epoch": mean_validation_curve.tolist(),
            "std_validation_loss_by_epoch": std_validation_curve.tolist(),
            "selected_epoch": selected_epoch,
            "selection_rule": "minimum arithmetic mean of the two inner validation losses",
        }
        write_json(fold_output / "inner_epoch_selection.json", selection)
        print(f"Selected epoch count: {selected_epoch} (mean inner validation loss {mean_validation_curve[selected_epoch - 1]:.5f})")

        # Final refit: the outer fold's prepared tensors were normalized using
        # only the 60 outer-training cases by the upstream preparation script.
        final_seed = args.seed + fold_number * 10000 + 900
        final_model, final_history = fit_model(
            data.adjacency,
            info["X_train"], info["mask_train"], info["y_train"],
            args, device, final_seed, selected_epoch,
        )
        for row in final_history:
            outer_history_rows.append({"fold": fold_number, "seed": final_seed, **row})

        final_model.eval()
        x_test, mask_test, y_test = to_device_arrays(
            info["X_test"], info["mask_test"], info["y_test"], device
        )
        with torch.no_grad():
            test_logits_tensor = final_model(x_test, mask_test)
        test_logits = test_logits_tensor.detach().cpu().numpy().astype(np.float64)
        if not np.isfinite(test_logits).all():
            raise FloatingPointError(f"Fold {fold_number}: test logits are non-finite.")

        fold_metrics = classification_metrics(
            info["y_test"], test_logits, DEFAULT_ROOT_CAUSE_ORDER
        )
        train_counts = np.bincount(info["y_train"], minlength=5)
        majority_class = int(np.flatnonzero(train_counts == train_counts.max())[0])
        majority_baseline_accuracy = float(np.mean(info["y_test"] == majority_class))
        fold_metrics["majority_class_baseline"] = {
            "predicted_class": DEFAULT_ROOT_CAUSE_ORDER[majority_class],
            "accuracy_top1": majority_baseline_accuracy,
        }
        fold_results[str(fold_number)] = {
            "selected_epochs": selected_epoch,
            "outer_test_repetition": fold_number,
            "metrics": fold_metrics,
            "inner_epoch_selection": "inner_epoch_selection.json",
            "checkpoint": f"fold_{fold_number}/model.pt",
        }

        prediction_rows = save_fold_predictions(
            fold_output / "predictions.csv",
            fold_number,
            info["test_rows"],
            info["y_test"],
            test_logits,
            DEFAULT_ROOT_CAUSE_ORDER,
        )
        all_prediction_rows.extend(prediction_rows)
        all_true.extend(info["y_test"].tolist())
        all_logits.extend(test_logits.tolist())

        checkpoint = {
            "format_version": 1,
            "model_state_dict": {
                name: tensor.detach().cpu()
                for name, tensor in final_model.state_dict().items()
            },
            "model_config": config["model"],
            "fold": fold_number,
            "selected_epochs": selected_epoch,
            "seed": final_seed,
            "class_order": list(DEFAULT_ROOT_CAUSE_ORDER),
            "node_order": list(DEFAULT_NODE_ORDER),
            "outer_normalization": info["normalization"],
            "evaluation_window": config["evaluation_window"],
        }
        torch.save(checkpoint, fold_output / "model.pt")
        write_json(fold_output / "metrics.json", fold_metrics)
        write_json(fold_output / "outer_training_history.json", final_history)
        print(
            f"Outer test: top1={fold_metrics['accuracy_top1']:.3f}, "
            f"macro-F1={fold_metrics['macro_f1']:.3f}, "
            f"top3={fold_metrics['accuracy_top3']:.3f}, "
            f"MRR={fold_metrics['mean_reciprocal_rank']:.3f}"
        )

    save_csv(
        run_dir / "inner_validation_history.csv",
        ["fold", "inner_train_repetition", "inner_validation_repetition", "seed", "epoch", "train_loss", "validation_loss"],
        inner_history_rows,
    )
    save_csv(
        run_dir / "inner_epoch_selection.csv",
        ["fold", "epoch", "mean_inner_validation_loss", "std_inner_validation_loss"],
        selection_rows,
    )
    save_csv(
        run_dir / "outer_training_history.csv",
        ["fold", "seed", "epoch", "train_loss"],
        outer_history_rows,
    )

    aggregate_logits = np.asarray(all_logits, dtype=np.float64)
    aggregate_true = np.asarray(all_true, dtype=np.int64)
    aggregate_metrics = classification_metrics(
        aggregate_true, aggregate_logits, DEFAULT_ROOT_CAUSE_ORDER
    )
    aggregate_metrics["majority_baseline_accuracy_top1"] = float(1.0 / len(DEFAULT_ROOT_CAUSE_ORDER))
    aggregate_metrics["evaluation_protocol"] = (
        "Pooled out-of-fold predictions: every case is evaluated exactly once "
        "as part of its held-out repetition."
    )
    save_csv(
        run_dir / "all_outer_test_predictions.csv",
        list(all_prediction_rows[0].keys()),
        all_prediction_rows,
    )

    results = {
        "status": "COMPLETED",
        "run_dir": str(run_dir),
        "fold_results": fold_results,
        "pooled_out_of_fold_metrics": aggregate_metrics,
        "evaluation_cases": len(all_true),
        "folds_completed": args.folds,
        "training_claim": "Model trained and evaluated using the specified grouped nested protocol.",
        "important_scope_note": (
            "This is window-based/offline diagnosis using the full 120-second "
            "window, including 60 seconds after injection. It is not an online "
            "prediction made before post-injection observations are available."
        ),
    }
    write_json(run_dir / "results.json", results)
    metadata["run_finished_utc"] = datetime.now(timezone.utc).isoformat()
    metadata["status"] = "COMPLETED"
    write_json(run_dir / "run_metadata.json", metadata)

    print("\n========== POOLED OUT-OF-FOLD RESULTS ==========")
    print(json.dumps(aggregate_metrics, indent=2))
    print(f"\nRun artifacts: {run_dir}")
    print(f"Prepared dataset inputs were read-only; artifacts were written under {run_dir}.")
    return run_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train/evaluate GRUGNN with grouped nested repetition cross-validation."
    )
    parser.add_argument(
        "--data-dir", default=None,
        help="Prepared run directory. Defaults to newest directory containing preparation_summary.json.",
    )
    parser.add_argument(
        "--output-dir", default="ai/data/experiments/gru_gnn",
        help="Output root (default: ignored ai/data/experiments/gru_gnn).",
    )
    parser.add_argument("--folds", type=int, nargs="+", choices=(1, 2, 3), default=(1, 2, 3))
    parser.add_argument("--max-epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-channels", type=int, default=32)
    parser.add_argument("--graph-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20261222)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--deterministic", action=argparse.BooleanOptionalAction, default=True,
        help="Request deterministic PyTorch algorithms where supported (default: true).",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Validate prepared data and inner split preprocessing; do not train or write outputs.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.max_epochs <= 0:
        parser.error("--max-epochs must be positive")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")
    if args.weight_decay < 0:
        parser.error("--weight-decay cannot be negative")
    if args.hidden_channels <= 0 or args.graph_layers <= 0:
        parser.error("--hidden-channels and --graph-layers must be positive")
    if not 0.0 <= args.dropout < 1.0:
        parser.error("--dropout must be in [0, 1)")
    if args.threads <= 0:
        parser.error("--threads must be positive")
    args.folds = sorted(set(args.folds))
    try:
        run(args)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
