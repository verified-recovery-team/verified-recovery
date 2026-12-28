#!/usr/bin/env python3
"""Leakage-aware nested grouped-CV training for the Online Boutique 2026 data.

This runner is deliberately separate from the original RE2 GRU-GNN runner.
It keeps the anomaly and SLA-failure campaigns independent, uses
MaskedGRUGNN, and refits preprocessing inside every inner and outer split.

Anomaly training requires --allow-unassessed-anomaly-cases because the source
README reports 50 silent anomaly injections but does not identify their IDs.
All 300 anomaly cases are retained; none are excluded automatically.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import Tensor, nn

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.models.gru_gnn import (  # noqa: E402
    DEFAULT_NODE_ORDER,
    DEFAULT_ROOT_CAUSE_ORDER,
)
from ai.models.gru_gnn_masked import MaskedGRUGNN  # noqa: E402
from ai.scripts.training.train_gru_gnn import (  # noqa: E402
    classification_metrics,
    prepare_inner_split,
    save_csv,
    save_fold_predictions,
    seed_everything,
    to_device_arrays,
)

NODES = tuple(DEFAULT_NODE_ORDER)
ROOT_CAUSES = tuple(DEFAULT_ROOT_CAUSE_ORDER)
LABEL_MAP = {name: index for index, name in enumerate(ROOT_CAUSES)}
CHANNELS = ("cpu", "mem", "latency_50", "latency_90", "workload")
FAULT_MAP = {
    "cpu": 0,
    "delay": 1,
    "disk": 2,
    "loss": 3,
    "mem": 4,
    "socket": 5,
    "failure": 6,
}
SEQ_LEN = 120
INNER_FOLDS = 3
AUTHOR_REPORTED_SILENT_ANOMALIES = 50


@dataclass
class CampaignData:
    name: str
    raw: np.ndarray
    observation_mask: np.ndarray
    labels: np.ndarray
    fault_labels: np.ndarray
    rows: list[dict[str, str]]
    case_index_by_id: dict[str, int]
    repetitions: tuple[int, ...]


@dataclass
class Prepared2026Data:
    root: Path
    summary: dict[str, Any]
    feature_mask: np.ndarray
    adjacency: np.ndarray
    edge_index: np.ndarray
    campaigns: dict[str, CampaignData]


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def assert_counts(labels: np.ndarray, expected_per_class: int, context: str) -> None:
    counts = np.bincount(labels, minlength=len(ROOT_CAUSES))
    expected = np.full(len(ROOT_CAUSES), expected_per_class, dtype=np.int64)
    if not np.array_equal(counts, expected):
        raise ValueError(
            f"{context}: expected class counts {expected.tolist()}, "
            f"found {counts.tolist()}"
        )


def load_campaign(root: Path, name: str) -> CampaignData:
    raw_path = root / f"X_raw_{name}.npy"
    mask_path = root / f"observation_mask_{name}.npy"
    labels_path = root / f"labels_{name}.npy"
    fault_path = root / f"fault_type_labels_{name}.npy"
    manifest_path = root / f"{name}_case_manifest.csv"

    raw = np.load(raw_path, allow_pickle=False)
    observation_mask = np.load(mask_path, allow_pickle=False)
    labels = np.load(labels_path, allow_pickle=False)
    fault_labels = np.load(fault_path, allow_pickle=False)
    rows = read_manifest(manifest_path)

    expected_cases = 300 if name == "anomaly" else 100
    expected_repetitions = 10 if name == "anomaly" else 20
    if raw.shape != (expected_cases, SEQ_LEN, 11, 5):
        raise ValueError(f"{name}: unexpected raw tensor shape {raw.shape}")
    if raw.dtype != np.float32:
        raise TypeError(f"{name}: raw tensor must be float32, got {raw.dtype}")
    if observation_mask.shape != raw.shape or observation_mask.dtype != np.bool_:
        raise ValueError(f"{name}: observation mask shape/dtype mismatch")
    if labels.shape != (expected_cases,) or labels.dtype != np.int64:
        raise ValueError(f"{name}: labels shape/dtype mismatch")
    if fault_labels.shape != (expected_cases,) or fault_labels.dtype != np.int64:
        raise ValueError(f"{name}: fault-label shape/dtype mismatch")
    if len(rows) != expected_cases:
        raise ValueError(f"{name}: manifest has {len(rows)} rows, expected {expected_cases}")
    if not np.array_equal(observation_mask, np.isfinite(raw)):
        raise ValueError(f"{name}: observation mask is not exactly the finite-value mask")
    if np.isinf(raw).any():
        raise ValueError(f"{name}: raw tensor contains infinite values")
    if np.isfinite(raw[:, :, 10, :]).any() or observation_mask[:, :, 10, :].any():
        raise ValueError(f"{name}: Redis must be entirely unobserved")

    ids = [row["case_id"] for row in rows]
    if len(set(ids)) != expected_cases:
        raise ValueError(f"{name}: manifest case IDs are not unique")
    if not np.array_equal(labels, np.asarray([int(row["label"]) for row in rows])):
        raise ValueError(f"{name}: tensor labels do not match manifest order")
    if not np.array_equal(
        fault_labels,
        np.asarray([int(row["fault_type_label"]) for row in rows]),
    ):
        raise ValueError(f"{name}: fault labels do not match manifest order")

    # Every root-cause candidate must have genuine telemetry in every case;
    # otherwise MaskedGRUGNN correctly refuses to score that sample.
    candidate_indices = [NODES.index(service) for service in ROOT_CAUSES]
    available_nodes = observation_mask.any(axis=1).any(axis=-1)
    if not available_nodes[:, candidate_indices].all():
        raise ValueError(f"{name}: at least one root-cause candidate is unavailable in a case")

    repetitions = tuple(sorted({int(row["repetition"]) for row in rows}))
    if repetitions != tuple(range(1, expected_repetitions + 1)):
        raise ValueError(f"{name}: unexpected repetitions {repetitions}")

    expected_per_class_per_rep = 6 if name == "anomaly" else 1
    for repetition in repetitions:
        group = [row for row in rows if int(row["repetition"]) == repetition]
        expected_group_size = 30 if name == "anomaly" else 5
        if len(group) != expected_group_size:
            raise ValueError(
                f"{name}: repetition {repetition} has {len(group)} cases, "
                f"expected {expected_group_size}"
            )
        group_labels = np.asarray([int(row["label"]) for row in group], dtype=np.int64)
        assert_counts(
            group_labels,
            expected_per_class_per_rep,
            f"{name} repetition {repetition}",
        )

        if name == "anomaly":
            pairs = [(row["root_cause"], row["fault_type"]) for row in group]
            if len(set(pairs)) != 30:
                raise ValueError(
                    f"anomaly repetition {repetition} does not contain all 30 service/fault pairs"
                )
        else:
            roots = [row["root_cause"] for row in group]
            if set(roots) != set(ROOT_CAUSES) or len(set(roots)) != 5:
                raise ValueError(f"failure repetition {repetition} is not one case per root cause")
            if any(row["fault_type"] != "failure" for row in group):
                raise ValueError(f"failure repetition {repetition} has a non-failure fault label")

    return CampaignData(
        name=name,
        raw=raw,
        observation_mask=observation_mask,
        labels=labels,
        fault_labels=fault_labels,
        rows=rows,
        case_index_by_id={case_id: index for index, case_id in enumerate(ids)},
        repetitions=repetitions,
    )


def load_prepared_data(data_dir: Path) -> Prepared2026Data:
    root = data_dir.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Prepared data directory does not exist: {root}")
    summary_path = root / "preparation_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("status") != "RAW_DATA_PREPARATION_PASSED":
        raise ValueError("Prepared-data summary is not marked RAW_DATA_PREPARATION_PASSED")
    if summary.get("case_count") != 400 or summary.get("campaigns_kept_separate") is not True:
        raise ValueError("Prepared-data summary does not match the audited 400-case contract")
    if summary.get("preprocessing", {}).get("folds_created") is not False:
        raise ValueError("Expected raw, unnormalized campaign tensors")
    if summary.get("preprocessing", {}).get("normalization_applied") is not False:
        raise ValueError("Expected raw, unnormalized campaign tensors")
    if summary.get("labels", {}).get("root_cause") != LABEL_MAP:
        raise ValueError("Root-cause label mapping differs from the model class order")
    if summary.get("labels", {}).get("fault_type") != FAULT_MAP:
        raise ValueError("Fault-type label mapping differs from the prepared-data contract")
    contract = summary.get("tensor_contract", {})
    if contract.get("node_order") != list(NODES):
        raise ValueError("Tensor node order differs from the model's canonical node order")
    if contract.get("channel_order") != list(CHANNELS):
        raise ValueError("Tensor channel order differs from the expected five features")
    if contract.get("shape_per_campaign") != "[cases, 120, 11, 5]":
        raise ValueError("Unexpected prepared tensor contract")
    duplicate_audit = summary.get("duplicate_audit", {})
    if any(int(value) != 0 for value in duplicate_audit.values()):
        raise ValueError(f"Prepared-data duplicate audit is not clean: {duplicate_audit}")
    silent_info = summary.get("silent_anomaly_cases", {})
    if silent_info.get("author_reported_count") != AUTHOR_REPORTED_SILENT_ANOMALIES:
        raise ValueError("Silent-anomaly metadata differs from the documented 50-case warning")
    if silent_info.get("individual_case_ids_published_in_readme") is not False:
        raise ValueError("Expected unresolved individual silent-anomaly identities")

    artifacts = summary.get("artifacts_sha256", {})
    for filename, expected_hash in artifacts.items():
        artifact_path = root / filename
        if not artifact_path.is_file():
            raise FileNotFoundError(f"Missing prepared artifact: {artifact_path}")
        actual_hash = sha256_file(artifact_path)
        if actual_hash != expected_hash:
            raise ValueError(f"SHA-256 mismatch for prepared artifact: {filename}")

    feature_mask = np.load(root / "feature_mask.npy", allow_pickle=False)
    adjacency = np.load(root / "adjacency.npy", allow_pickle=False)
    edge_index = np.load(root / "edge_index.npy", allow_pickle=False)
    graph = json.loads((root / "graph.json").read_text(encoding="utf-8"))

    if feature_mask.shape != (11, 5) or feature_mask.dtype != np.bool_:
        raise ValueError("feature_mask must be boolean with shape [11,5]")
    if not feature_mask[:10].all() or feature_mask[10].any():
        raise ValueError("Expected five available channels for ten services and no Redis channels")
    if adjacency.shape != (11, 11) or int(adjacency.sum()) != 15:
        raise ValueError("Expected the original 11-node, 15-edge adjacency matrix")
    if edge_index.shape != (2, 15):
        raise ValueError("edge_index must have shape [2,15]")
    graph_nodes = [node["id"] for node in graph.get("nodes", [])]
    if tuple(graph_nodes) != NODES:
        raise ValueError("Graph node order differs from the model's canonical node order")
    if len(graph.get("edges", [])) != 15:
        raise ValueError("Graph JSON must contain exactly 15 directed edges")
    expected_edges = {tuple(pair) for pair in np.argwhere(adjacency == 1.0).tolist()}
    actual_edges = {tuple(map(int, pair)) for pair in edge_index.T.tolist()}
    if len(actual_edges) != 15 or actual_edges != expected_edges:
        raise ValueError("edge_index does not exactly represent the 15 adjacency edges")

    campaigns = {
        "anomaly": load_campaign(root, "anomaly"),
        "failure": load_campaign(root, "failure"),
    }
    return Prepared2026Data(
        root=root,
        summary=summary,
        feature_mask=feature_mask,
        adjacency=adjacency.astype(np.float32, copy=False),
        edge_index=edge_index,
        campaigns=campaigns,
    )


def validate_preprocessed_split(
    prepared: dict[str, Any],
    campaign: str,
    fold: int,
    split_name: str,
) -> None:
    for key in ("X_train", "X_validation"):
        values = prepared[key]
        if values.ndim != 4 or values.shape[1:] != (SEQ_LEN, 11, 5):
            raise ValueError(f"{campaign} fold {fold} {split_name}: invalid {key} shape")
        if not np.isfinite(values).all():
            raise ValueError(f"{campaign} fold {fold} {split_name}: {key} contains non-finite values")
    for key in ("mask_train", "mask_validation"):
        if prepared[key].dtype != np.bool_:
            raise TypeError(f"{campaign} fold {fold} {split_name}: {key} must be boolean")
    if prepared["X_train"].shape != prepared["mask_train"].shape:
        raise ValueError(f"{campaign} fold {fold} {split_name}: training mask shape mismatch")
    if prepared["X_validation"].shape != prepared["mask_validation"].shape:
        raise ValueError(f"{campaign} fold {fold} {split_name}: validation mask shape mismatch")
    if prepared["X_train"][:, :, 10, :].any() or prepared["X_validation"][:, :, 10, :].any():
        raise ValueError(f"{campaign} fold {fold} {split_name}: unavailable Redis values are nonzero")


def get_rows_for_repetitions(
    rows: list[dict[str, str]], repetitions: Sequence[int]
) -> list[dict[str, str]]:
    selected = set(int(value) for value in repetitions)
    return [row for row in rows if int(row["repetition"]) in selected]


def get_indices(data: CampaignData, rows: Sequence[dict[str, str]]) -> np.ndarray:
    return np.asarray([data.case_index_by_id[row["case_id"]] for row in rows], dtype=np.int64)


def build_fold_plan(
    prepared_data: Prepared2026Data,
    data: CampaignData,
    fold: int,
) -> dict[str, Any]:
    if fold not in data.repetitions:
        raise ValueError(f"{data.name}: fold {fold} is not a repetition")

    outer_train_repetitions = [rep for rep in data.repetitions if rep != fold]
    outer_test_repetitions = [fold]
    train_rows = get_rows_for_repetitions(data.rows, outer_train_repetitions)
    test_rows = get_rows_for_repetitions(data.rows, outer_test_repetitions)
    expected_train = 270 if data.name == "anomaly" else 95
    expected_test = 30 if data.name == "anomaly" else 5
    if len(train_rows) != expected_train or len(test_rows) != expected_test:
        raise ValueError(
            f"{data.name} fold {fold}: expected train/test {expected_train}/{expected_test}, "
            f"got {len(train_rows)}/{len(test_rows)}"
        )

    inner_groups = [
        group.astype(int).tolist()
        for group in np.array_split(np.asarray(outer_train_repetitions, dtype=np.int64), INNER_FOLDS)
    ]
    if any(not group for group in inner_groups):
        raise ValueError(f"{data.name} fold {fold}: empty inner validation group")

    inner_splits: list[dict[str, Any]] = []
    per_repetition_class_count = 6 if data.name == "anomaly" else 1
    for inner_index, validation_repetitions in enumerate(inner_groups):
        validation_set = set(validation_repetitions)
        inner_train_repetitions = [
            rep for rep in outer_train_repetitions if rep not in validation_set
        ]
        inner_train_rows = get_rows_for_repetitions(data.rows, inner_train_repetitions)
        inner_validation_rows = get_rows_for_repetitions(data.rows, validation_repetitions)
        train_indices = get_indices(data, inner_train_rows)
        validation_indices = get_indices(data, inner_validation_rows)

        assert_counts(
            data.labels[train_indices],
            per_repetition_class_count * len(inner_train_repetitions),
            f"{data.name} fold {fold} inner train {inner_index + 1}",
        )
        assert_counts(
            data.labels[validation_indices],
            per_repetition_class_count * len(validation_repetitions),
            f"{data.name} fold {fold} inner validation {inner_index + 1}",
        )
        if np.intersect1d(train_indices, validation_indices).size:
            raise ValueError(f"{data.name} fold {fold}: inner train/validation overlap")

        # This also checks that the existing preprocessing routine works for
        # the 2026 tensor contract without using validation statistics.
        preview = prepare_inner_split(
            data.raw,
            data.observation_mask,
            prepared_data.feature_mask,
            data.labels,
            train_indices,
            validation_indices,
        )
        validate_preprocessed_split(preview, data.name, fold, f"inner-{inner_index + 1}")

        inner_splits.append({
            "index": inner_index + 1,
            "train_repetitions": inner_train_repetitions,
            "validation_repetitions": validation_repetitions,
            "train_case_ids": [row["case_id"] for row in inner_train_rows],
            "validation_case_ids": [row["case_id"] for row in inner_validation_rows],
            "train_indices": train_indices,
            "validation_indices": validation_indices,
            "train_cases": len(inner_train_rows),
            "validation_cases": len(inner_validation_rows),
        })

    outer_train_indices = get_indices(data, train_rows)
    outer_test_indices = get_indices(data, test_rows)
    outer_preview = prepare_inner_split(
        data.raw,
        data.observation_mask,
        prepared_data.feature_mask,
        data.labels,
        outer_train_indices,
        outer_test_indices,
    )
    validate_preprocessed_split(outer_preview, data.name, fold, "outer")
    assert_counts(
        outer_preview["y_train"],
        per_repetition_class_count * len(outer_train_repetitions),
        f"{data.name} fold {fold} outer train",
    )
    assert_counts(
        outer_preview["y_validation"],
        per_repetition_class_count,
        f"{data.name} fold {fold} outer test",
    )

    return {
        "fold": fold,
        "train_rows": train_rows,
        "test_rows": test_rows,
        "train_indices": outer_train_indices,
        "test_indices": outer_test_indices,
        "train_repetitions": outer_train_repetitions,
        "test_repetition": fold,
        "inner_splits": inner_splits,
    }


def make_masked_model(adjacency: np.ndarray, args: argparse.Namespace) -> MaskedGRUGNN:
    return MaskedGRUGNN(
        adjacency=torch.from_numpy(np.asarray(adjacency, dtype=np.float32)),
        input_channels=10,  # five telemetry channels plus five observation-mask channels
        hidden_channels=args.hidden_channels,
        num_classes=len(ROOT_CAUSES),
        dropout=args.dropout,
        num_graph_layers=args.graph_layers,
    )


def evaluate_masked_loss(
    model: MaskedGRUGNN,
    x: Tensor,
    mask: Tensor,
    labels: Tensor,
    batch_size: int,
) -> float:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_cases = 0
    with torch.no_grad():
        for start in range(0, labels.shape[0], batch_size):
            end = min(start + batch_size, labels.shape[0])
            logits = model(x[start:end], mask[start:end])
            loss = criterion(logits, labels[start:end])
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Validation loss became non-finite")
            batch_count = end - start
            total_loss += float(loss.item()) * batch_count
            total_cases += batch_count
    return total_loss / total_cases


def fit_masked_model(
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
) -> tuple[MaskedGRUGNN, list[dict[str, float]]]:
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    if x_train_np.shape[0] != y_train_np.shape[0] or x_train_np.shape != mask_train_np.shape:
        raise ValueError("Training tensor, mask, and labels do not match")

    has_validation = x_validation_np is not None
    if has_validation and (
        mask_validation_np is None
        or y_validation_np is None
        or x_validation_np.shape != mask_validation_np.shape
        or x_validation_np.shape[0] != y_validation_np.shape[0]
    ):
        raise ValueError("Validation arrays are incomplete or incompatible")

    seed_everything(seed, deterministic=args.deterministic)
    model = make_masked_model(adjacency, args).to(device)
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
                raise FloatingPointError(f"Training loss became non-finite at epoch {epoch}")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            if not bool(torch.isfinite(grad_norm)):
                raise FloatingPointError(f"Gradient norm became non-finite at epoch {epoch}")
            optimizer.step()

            batch_count = batch_y.shape[0]
            weighted_loss += float(loss.detach().item()) * batch_count
            samples_seen += batch_count

        row = {
            "epoch": float(epoch),
            "train_loss": weighted_loss / samples_seen,
        }
        if has_validation:
            row["validation_loss"] = evaluate_masked_loss(
                model, x_validation, mask_validation, y_validation, args.batch_size
            )
        history.append(row)

    return model, history


def smoke_test_masked_forward(
    data: Prepared2026Data,
    campaign: CampaignData,
    plan: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    """Exercise the real 2026 observation masks through MaskedGRUGNN."""
    outer = prepare_inner_split(
        campaign.raw,
        campaign.observation_mask,
        data.feature_mask,
        campaign.labels,
        plan["train_indices"],
        plan["test_indices"],
    )
    count = min(2, outer["X_validation"].shape[0])
    x, mask, _ = to_device_arrays(
        outer["X_validation"][:count],
        outer["mask_validation"][:count],
        outer["y_validation"][:count],
        torch.device("cpu"),
    )
    model = make_masked_model(data.adjacency, args).cpu().eval()
    with torch.no_grad():
        logits = model(x, mask)
    if tuple(logits.shape) != (count, len(ROOT_CAUSES)) or not bool(torch.isfinite(logits).all()):
        raise ValueError(f"{campaign.name}: MaskedGRUGNN forward smoke test failed")
    print(
        f"{campaign.name}: MaskedGRUGNN forward smoke test passed "
        f"({count} real samples, logits={tuple(logits.shape)}, Redis unavailable)."
    )


def git_revision() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def unique_run_dir(output_root: Path) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    candidate = output_root / stamp
    suffix = 1
    while candidate.exists():
        candidate = output_root / f"{stamp}-{suffix:02d}"
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def collect_input_hashes(data: Prepared2026Data) -> dict[str, str]:
    paths = [
        data.root / "preparation_summary.json",
        data.root / "feature_mask.npy",
        data.root / "adjacency.npy",
        data.root / "edge_index.npy",
        data.root / "graph.json",
        data.root / "case_manifest.csv",
    ]
    for campaign in ("anomaly", "failure"):
        paths.extend([
            data.root / f"X_raw_{campaign}.npy",
            data.root / f"observation_mask_{campaign}.npy",
            data.root / f"labels_{campaign}.npy",
            data.root / f"fault_type_labels_{campaign}.npy",
            data.root / f"{campaign}_case_manifest.csv",
        ])
    paths.extend([
        REPO_ROOT / "ai/models/gru_gnn.py",
        REPO_ROOT / "ai/models/gru_gnn_masked.py",
        REPO_ROOT / "ai/scripts/training/train_gru_gnn.py",
        Path(__file__).resolve(),
    ])
    return {
        str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path): sha256_file(path)
        for path in paths
    }


def serialize_plan(plan: dict[str, Any]) -> dict[str, Any]:
    return {
        "outer_fold": plan["fold"],
        "outer_train_repetitions": plan["train_repetitions"],
        "outer_test_repetition": plan["test_repetition"],
        "outer_train_cases": len(plan["train_rows"]),
        "outer_test_cases": len(plan["test_rows"]),
        "inner_splits": [
            {
                "index": split["index"],
                "train_repetitions": split["train_repetitions"],
                "validation_repetitions": split["validation_repetitions"],
                "train_cases": split["train_cases"],
                "validation_cases": split["validation_cases"],
                "train_case_ids": split["train_case_ids"],
                "validation_case_ids": split["validation_case_ids"],
            }
            for split in plan["inner_splits"]
        ],
    }


def run_campaign(
    data: Prepared2026Data,
    campaign: CampaignData,
    plans: list[dict[str, Any]],
    run_dir: Path,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    campaign_dir = run_dir / campaign.name
    campaign_dir.mkdir(parents=True, exist_ok=False)
    write_json(
        campaign_dir / "inner_group_splits.json",
        {str(plan["fold"]): serialize_plan(plan) for plan in plans},
    )

    inner_history_rows: list[dict[str, Any]] = []
    selection_rows: list[dict[str, Any]] = []
    outer_history_rows: list[dict[str, Any]] = []
    all_prediction_rows: list[dict[str, Any]] = []
    all_true: list[int] = []
    all_logits: list[list[float]] = []
    evaluated_case_ids: list[str] = []
    fold_results: dict[str, Any] = {}

    campaign_seed_offset = 100000 if campaign.name == "anomaly" else 200000

    for plan in plans:
        fold = plan["fold"]
        print(f"\n========== {campaign.name.upper()} OUTER FOLD {fold} ==========")
        fold_dir = campaign_dir / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=False)

        validation_curves: list[list[float]] = []
        validation_weights: list[int] = []
        inner_details: list[dict[str, Any]] = []

        for split in plan["inner_splits"]:
            inner = prepare_inner_split(
                campaign.raw,
                campaign.observation_mask,
                data.feature_mask,
                campaign.labels,
                split["train_indices"],
                split["validation_indices"],
            )
            inner_seed = (
                args.seed + campaign_seed_offset + fold * 10000 + split["index"] * 100
            )
            _, history = fit_masked_model(
                data.adjacency,
                inner["X_train"],
                inner["mask_train"],
                inner["y_train"],
                args,
                device,
                inner_seed,
                args.max_epochs,
                inner["X_validation"],
                inner["mask_validation"],
                inner["y_validation"],
            )
            curve = [float(row["validation_loss"]) for row in history]
            validation_curves.append(curve)
            validation_weights.append(split["validation_cases"])

            detail = {
                "inner_split": split["index"],
                "train_repetitions": split["train_repetitions"],
                "validation_repetitions": split["validation_repetitions"],
                "train_cases": split["train_cases"],
                "validation_cases": split["validation_cases"],
                "seed": inner_seed,
                "normalization_medians": inner["medians"].tolist(),
                "normalization_means": inner["means"].tolist(),
                "normalization_scales": inner["scales"].tolist(),
            }
            inner_details.append(detail)
            for row in history:
                inner_history_rows.append({
                    "campaign": campaign.name,
                    "fold": fold,
                    "inner_split": split["index"],
                    "inner_train_repetitions": ";".join(map(str, split["train_repetitions"])),
                    "inner_validation_repetitions": ";".join(map(str, split["validation_repetitions"])),
                    "seed": inner_seed,
                    **row,
                })
            best_epoch = int(np.argmin(curve) + 1)
            print(
                f"Inner split {split['index']}: train={split['train_cases']}, "
                f"validation={split['validation_cases']}, "
                f"best loss={min(curve):.5f} at epoch={best_epoch}"
            )

        curve_matrix = np.asarray(validation_curves, dtype=np.float64)
        weights = np.asarray(validation_weights, dtype=np.float64)
        mean_validation_curve = np.average(curve_matrix, axis=0, weights=weights)
        variance = np.average(
            (curve_matrix - mean_validation_curve[None, :]) ** 2,
            axis=0,
            weights=weights,
        )
        std_validation_curve = np.sqrt(variance)
        selected_epoch = int(np.argmin(mean_validation_curve) + 1)

        for epoch_index, (mean_loss, std_loss) in enumerate(
            zip(mean_validation_curve, std_validation_curve), start=1
        ):
            selection_rows.append({
                "campaign": campaign.name,
                "fold": fold,
                "epoch": epoch_index,
                "case_weighted_mean_inner_validation_loss": float(mean_loss),
                "case_weighted_std_inner_validation_loss": float(std_loss),
            })

        selection = {
            "campaign": campaign.name,
            "fold": fold,
            "outer_test_repetition": fold,
            "inner_splits": inner_details,
            "inner_validation_case_weights": validation_weights,
            "case_weighted_mean_validation_loss_by_epoch": mean_validation_curve.tolist(),
            "case_weighted_std_validation_loss_by_epoch": std_validation_curve.tolist(),
            "selected_epoch": selected_epoch,
            "selection_rule": (
                "minimum validation-loss mean weighted by each inner validation split's "
                "case count; each case contributes equally"
            ),
        }
        write_json(fold_dir / "inner_epoch_selection.json", selection)
        print(f"Selected epoch count: {selected_epoch}")

        # Refit preprocessing on all outer-training cases only. The outer test
        # repetition is transformed using these training-only statistics.
        outer = prepare_inner_split(
            campaign.raw,
            campaign.observation_mask,
            data.feature_mask,
            campaign.labels,
            plan["train_indices"],
            plan["test_indices"],
        )
        final_seed = args.seed + campaign_seed_offset + fold * 10000 + 900
        final_model, final_history = fit_masked_model(
            data.adjacency,
            outer["X_train"],
            outer["mask_train"],
            outer["y_train"],
            args,
            device,
            final_seed,
            selected_epoch,
        )
        for row in final_history:
            outer_history_rows.append({
                "campaign": campaign.name,
                "fold": fold,
                "seed": final_seed,
                **row,
            })

        final_model.eval()
        x_test, mask_test, y_test = to_device_arrays(
            outer["X_validation"],
            outer["mask_validation"],
            outer["y_validation"],
            device,
        )
        with torch.no_grad():
            logits_tensor = final_model(x_test, mask_test)
        logits = logits_tensor.detach().cpu().numpy().astype(np.float64)
        if not np.isfinite(logits).all():
            raise FloatingPointError(f"{campaign.name} fold {fold}: test logits are non-finite")

        metrics = classification_metrics(y_test.cpu().numpy(), logits, ROOT_CAUSES)
        metrics["majority_class_baseline_accuracy_top1"] = float(1.0 / len(ROOT_CAUSES))
        prediction_rows = save_fold_predictions(
            fold_dir / "predictions.csv",
            fold,
            plan["test_rows"],
            y_test.cpu().numpy(),
            logits,
            ROOT_CAUSES,
        )
        all_prediction_rows.extend(prediction_rows)
        all_true.extend(y_test.cpu().numpy().tolist())
        all_logits.extend(logits.tolist())
        evaluated_case_ids.extend(row["case_id"] for row in plan["test_rows"])

        model_config = {
            "class": "MaskedGRUGNN",
            "input_channels_after_mask_concat": 10,
            "telemetry_channels": 5,
            "hidden_channels": args.hidden_channels,
            "num_classes": len(ROOT_CAUSES),
            "dropout": args.dropout,
            "graph_layers": args.graph_layers,
            "class_order": list(ROOT_CAUSES),
            "node_order": list(NODES),
            "channel_order": list(CHANNELS),
            "dynamic_node_availability": "observation_mask.any(time, feature)",
            "unavailable_node_policy": "zero embedding and disable all incident edges per sample",
        }
        checkpoint = {
            "format_version": 1,
            "model_state_dict": {
                key: value.detach().cpu()
                for key, value in final_model.state_dict().items()
            },
            "model_config": model_config,
            "campaign": campaign.name,
            "fold": fold,
            "outer_test_repetition": fold,
            "selected_epochs": selected_epoch,
            "seed": final_seed,
            "class_order": list(ROOT_CAUSES),
            "node_order": list(NODES),
            "channel_order": list(CHANNELS),
            "feature_mask": data.feature_mask.tolist(),
            "adjacency": data.adjacency.tolist(),
            "outer_normalization": {
                "medians": outer["medians"].tolist(),
                "means": outer["means"].tolist(),
                "scales": outer["scales"].tolist(),
            },
            "evaluation_window": "injection-60s through injection+59s",
            "diagnosis_scope": "offline window-based diagnosis, not pre-injection prediction",
        }
        torch.save(checkpoint, fold_dir / "model.pt")
        write_json(fold_dir / "metrics.json", metrics)
        write_json(fold_dir / "outer_training_history.json", final_history)

        fold_results[str(fold)] = {
            "selected_epochs": selected_epoch,
            "outer_test_repetition": fold,
            "test_cases": len(plan["test_rows"]),
            "metrics": metrics,
            "inner_epoch_selection": f"fold_{fold}/inner_epoch_selection.json",
            "checkpoint": f"fold_{fold}/model.pt",
        }
        print(
            f"Outer test: top1={metrics['accuracy_top1']:.3f}, "
            f"macro-F1={metrics['macro_f1']:.3f}, "
            f"top3={metrics['accuracy_top3']:.3f}, "
            f"MRR={metrics['mean_reciprocal_rank']:.3f}"
        )

    expected_evaluated = sum(len(plan["test_rows"]) for plan in plans)
    if len(evaluated_case_ids) != expected_evaluated or len(set(evaluated_case_ids)) != len(evaluated_case_ids):
        raise ValueError(f"{campaign.name}: outer test cases were duplicated or omitted")
    if len(plans) == len(campaign.repetitions):
        if set(evaluated_case_ids) != {row["case_id"] for row in campaign.rows}:
            raise ValueError(f"{campaign.name}: full outer CV did not evaluate every case exactly once")

    save_csv(
        campaign_dir / "inner_validation_history.csv",
        [
            "campaign", "fold", "inner_split", "inner_train_repetitions",
            "inner_validation_repetitions", "seed", "epoch", "train_loss", "validation_loss",
        ],
        inner_history_rows,
    )
    save_csv(
        campaign_dir / "inner_epoch_selection.csv",
        [
            "campaign", "fold", "epoch",
            "case_weighted_mean_inner_validation_loss",
            "case_weighted_std_inner_validation_loss",
        ],
        selection_rows,
    )
    save_csv(
        campaign_dir / "outer_training_history.csv",
        ["campaign", "fold", "seed", "epoch", "train_loss"],
        outer_history_rows,
    )
    save_csv(
        campaign_dir / "all_outer_test_predictions.csv",
        list(all_prediction_rows[0].keys()),
        all_prediction_rows,
    )

    aggregate_metrics = classification_metrics(
        np.asarray(all_true, dtype=np.int64),
        np.asarray(all_logits, dtype=np.float64),
        ROOT_CAUSES,
    )
    aggregate_metrics["majority_baseline_accuracy_top1"] = float(1.0 / len(ROOT_CAUSES))
    aggregate_metrics["evaluation_protocol"] = (
        "Pooled out-of-fold predictions; each selected held-out repetition is evaluated once."
    )
    aggregate_metrics["evaluated_case_ids_are_unique"] = True

    result = {
        "status": "COMPLETED",
        "campaign": campaign.name,
        "run_dir": str(campaign_dir),
        "fold_results": fold_results,
        "pooled_out_of_fold_metrics": aggregate_metrics,
        "evaluation_cases": len(all_true),
        "folds_completed": [plan["fold"] for plan in plans],
        "total_campaign_cases": len(campaign.rows),
        "full_campaign_outer_cv": len(plans) == len(campaign.repetitions),
        "training_claim": "MaskedGRUGNN trained and evaluated using grouped nested repetition cross-validation.",
        "diagnosis_scope": (
            "Offline window-based diagnosis using the full 120-second window, "
            "including 60 seconds after injection; not a pre-injection or online prediction."
        ),
    }
    if campaign.name == "anomaly":
        result["anomaly_quality_warning"] = {
            "author_reported_silent_case_count": AUTHOR_REPORTED_SILENT_ANOMALIES,
            "individual_case_ids_known": False,
            "cases_excluded_automatically": 0,
            "all_300_cases_included": True,
            "interpretation": (
                "Metrics include all 300 cases because the 50 silent-case identities "
                "are not published in the source README. Results must be interpreted "
                "as evaluation on the released, unfiltered anomaly campaign."
            ),
        }
    write_json(campaign_dir / "results.json", result)
    print(f"\n{campaign.name} pooled out-of-fold metrics:")
    print(json.dumps(aggregate_metrics, indent=2))
    return result


def run(args: argparse.Namespace) -> Path | None:
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = REPO_ROOT / data_dir
    data = load_prepared_data(data_dir)

    campaign_names = ("anomaly", "failure") if args.campaign == "both" else (args.campaign,)
    if not args.dry_run and "anomaly" in campaign_names and not args.allow_unassessed_anomaly_cases:
        raise ValueError(
            "Anomaly training requires --allow-unassessed-anomaly-cases. "
            "The source reports 50 silent anomaly cases but does not identify them; "
            "the runner will retain all 300 and will not guess which cases to remove. "
            "Use --campaign failure to train only the failure campaign."
        )

    plans_by_campaign: dict[str, list[dict[str, Any]]] = {}
    print(f"Prepared 2026 dataset: {data.root}")
    print(f"Graph: {data.adjacency.shape[0]} nodes, {int(data.adjacency.sum())} directed edges")
    print("Model: MaskedGRUGNN; five root-cause classes")

    for campaign_name in campaign_names:
        campaign = data.campaigns[campaign_name]
        folds = args.folds if args.folds is not None else list(campaign.repetitions)
        if not folds:
            raise ValueError("At least one outer fold must be selected")
        maximum_fold = len(campaign.repetitions)
        if any(fold < 1 or fold > maximum_fold for fold in folds):
            raise ValueError(
                f"{campaign_name}: folds must be within 1..{maximum_fold}; received {folds}"
            )
        plans = [build_fold_plan(data, campaign, fold) for fold in folds]
        plans_by_campaign[campaign_name] = plans
        smoke_test_masked_forward(data, campaign, plans[0], args)
        print(
            f"\n{campaign_name}: cases={len(campaign.rows)}, outer folds={folds}, "
            f"inner grouped folds={INNER_FOLDS}"
        )
        for plan in plans:
            inner_sizes = [
                f"{split['train_cases']}/{split['validation_cases']}"
                for split in plan["inner_splits"]
            ]
            print(
                f"  Outer fold {plan['fold']}: "
                f"train={len(plan['train_rows'])}, test={len(plan['test_rows'])}; "
                f"inner train/validation={', '.join(inner_sizes)}"
            )

    if args.dry_run:
        print("\nDRY RUN PASSED: dataset hashes, campaign manifests, grouped folds, "
              "and fold-local preprocessing validated.")
        print("No training was run and no experiment output files were written.")
        return None

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this PyTorch environment")
    torch.set_num_threads(args.threads)

    output_root = Path(args.output_dir).expanduser()
    if not output_root.is_absolute():
        output_root = REPO_ROOT / output_root
    run_dir = unique_run_dir(output_root.resolve())

    model_config = {
        "class": "MaskedGRUGNN",
        "input_channels_after_mask_concat": 10,
        "telemetry_channels": 5,
        "hidden_channels": args.hidden_channels,
        "num_classes": len(ROOT_CAUSES),
        "dropout": args.dropout,
        "graph_layers": args.graph_layers,
        "class_order": list(ROOT_CAUSES),
        "node_order": list(NODES),
        "channel_order": list(CHANNELS),
        "unavailable_node_policy": "mask node embeddings and all incident directed edges per sample",
    }
    config = {
        "arguments": vars(args),
        "model": model_config,
        "optimizer": {
            "name": "AdamW",
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "gradient_clip_norm": 1.0,
        },
        "loss": "CrossEntropyLoss on raw logits; class-balanced grouped splits",
        "validation_protocol": (
            "Outer leave-one-repetition-out. Within each outer training set, split the "
            "remaining repetitions into three disjoint validation groups. Refit median "
            "imputation and z-score statistics on each inner-training subset only. "
            "Select epochs using case-weighted mean inner validation loss. Refit from "
            "scratch on all outer-training cases with newly fitted preprocessing, then "
            "evaluate the untouched outer test repetition once."
        ),
        "campaigns_kept_separate": True,
        "anomaly_silent_case_policy": (
            "Retain all 300 anomaly cases; 50 author-reported silent-case IDs are unknown. "
            "Training requires explicit acknowledgement via CLI flag."
        ),
        "evaluation_window": "injection-60s through injection+59s; offline window-based diagnosis",
        "device": str(device),
        "seed": args.seed,
        "inner_fold_count": INNER_FOLDS,
    }
    write_json(run_dir / "run_config.json", config)
    write_json(run_dir / "input_sha256.json", collect_input_hashes(data))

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
        "campaigns": campaign_names,
        "model_parameter_count": sum(parameter.numel() for parameter in make_masked_model(data.adjacency, args).parameters()),
        "run_status": "RUNNING",
    }
    write_json(run_dir / "run_metadata.json", metadata)

    campaign_results: dict[str, Any] = {}
    for campaign_name in campaign_names:
        campaign_results[campaign_name] = run_campaign(
            data,
            data.campaigns[campaign_name],
            plans_by_campaign[campaign_name],
            run_dir,
            args,
            device,
        )

    root_results = {
        "status": "COMPLETED",
        "run_dir": str(run_dir),
        "model": "MaskedGRUGNN",
        "campaigns_kept_separate": True,
        "campaign_results": campaign_results,
        "prepared_data_was_read_only": True,
        "original_re2_runner_and_experiments_modified": False,
    }
    write_json(run_dir / "results.json", root_results)
    metadata["run_finished_utc"] = datetime.now(timezone.utc).isoformat()
    metadata["run_status"] = "COMPLETED"
    write_json(run_dir / "run_metadata.json", metadata)

    print(f"\n========== RUN COMPLETED ==========")
    print(f"Run artifacts: {run_dir}")
    print("Prepared data, original RE2 runner, and previous experiment outputs were read-only.")
    return run_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train/evaluate MaskedGRUGNN on Online Boutique 2026 with grouped nested CV."
    )
    parser.add_argument(
        "--data-dir",
        default="ai/data/processed/online_boutique_2026/20261225T230336Z",
        help="Validated Online Boutique 2026 raw-data directory.",
    )
    parser.add_argument(
        "--campaign",
        choices=("anomaly", "failure", "both"),
        default="both",
        help="Train/evaluate campaigns independently; default: both.",
    )
    parser.add_argument(
        "--folds",
        type=int,
        nargs="+",
        default=None,
        help="Optional outer repetition fold subset. Default: every fold in selected campaign(s).",
    )
    parser.add_argument(
        "--output-dir",
        default="ai/data/experiments/gru_gnn_masked_2026",
        help="New ignored experiment-output root.",
    )
    parser.add_argument("--max-epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-channels", type=int, default=32)
    parser.add_argument("--graph-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Request deterministic PyTorch algorithms where supported.",
    )
    parser.add_argument(
        "--allow-unassessed-anomaly-cases",
        action="store_true",
        help="Explicitly acknowledge that 50 author-reported silent anomaly IDs are unknown; retain all 300.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate data, all selected grouped splits, and preprocessing; do not train or write outputs.",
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
        parser.error("--dropout must be in [0,1)")
    if args.threads <= 0:
        parser.error("--threads must be positive")
    if args.folds is not None:
        if any(fold <= 0 for fold in args.folds):
            parser.error("--folds values must be positive")
        if len(set(args.folds)) != len(args.folds):
            parser.error("--folds values must be unique")
        args.folds = sorted(args.folds)
    try:
        run(args)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
