#!/usr/bin/env python3
"""Train parameter-controlled GRU-only baselines on Online Boutique 2026.

This runner is separate from all existing training runners. It reuses the
validated 2026 campaign loader/fold planner and the original fold-local
preprocessor, but trains GRUOnly without graph message passing.

Models:
  * gru_only:          hidden_channels=32, expected 4,801 parameters
  * gru_only_matched:  hidden_channels=53, expected 11,269 parameters

The split planner, seed schedule, optimizer settings, epoch selection,
preprocessing and evaluation code are aligned with the 2026 MaskedGRUGNN run.
No dataset or existing experiment artifacts are modified.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import Tensor, nn

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.models.gru_only import GRUOnly  # noqa: E402
from ai.models.gru_gnn import DEFAULT_NODE_ORDER, DEFAULT_ROOT_CAUSE_ORDER  # noqa: E402
from ai.scripts.training.train_gru_gnn import (  # noqa: E402
    classification_metrics,
    prepare_inner_split,
    save_csv,
    save_fold_predictions,
    seed_everything,
    to_device_arrays,
)
from ai.scripts.training.train_gru_gnn_masked_2026 import (  # noqa: E402
    CHANNELS,
    INNER_FOLDS,
    NODES,
    ROOT_CAUSES,
    Prepared2026Data,
    CampaignData,
    build_fold_plan,
    load_prepared_data,
    serialize_plan,
    unique_run_dir,
    validate_preprocessed_split,
    write_json,
)

EXPECTED_PARAMETERS = {
    "gru_only": 4801,
    "gru_only_matched": 11269,
}
MODEL_HIDDEN_WIDTH = {
    "gru_only": 32,
    "gru_only_matched": 53,
}
MODEL_CLASSIFIER_WIDTH = {
    "gru_only": None,          # GRUOnly default: max(hidden // 2, 8) = 16
    "gru_only_matched": 16,    # Required to match the 11,265-parameter GNN budget.
}
CAMPAIGN_SEED_OFFSET = {
    "anomaly": 100000,
    "failure": 200000,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_revision() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
            check=True, capture_output=True, text=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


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
        REPO_ROOT / "ai/models/gru_only.py",
        REPO_ROOT / "ai/models/gru_gnn.py",
        REPO_ROOT / "ai/scripts/training/train_gru_gnn.py",
        REPO_ROOT / "ai/scripts/training/train_gru_gnn_masked_2026.py",
        Path(__file__).resolve(),
    ])
    return {
        str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path): sha256_file(path)
        for path in paths
    }


def make_model(args: argparse.Namespace) -> GRUOnly:
    model = GRUOnly(
        num_nodes=len(NODES),
        input_channels=10,
        hidden_channels=args.hidden_channels,
        num_classes=len(ROOT_CAUSES),
        dropout=args.dropout,
        classifier_width=MODEL_CLASSIFIER_WIDTH[args.model],
        node_names=DEFAULT_NODE_ORDER,
        class_node_names=DEFAULT_ROOT_CAUSE_ORDER,
    )
    actual = sum(parameter.numel() for parameter in model.parameters())
    expected = EXPECTED_PARAMETERS[args.model]
    if actual != expected:
        raise ValueError(
            f"{args.model}: expected {expected:,} parameters, found {actual:,}. "
            "Do not continue until the parameter budget is reconciled."
        )
    return model


def evaluate_loss(
    model: GRUOnly,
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
            count = end - start
            total_loss += float(loss.item()) * count
            total_cases += count
    return total_loss / total_cases


def fit_model(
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
) -> tuple[GRUOnly, list[dict[str, float]]]:
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    if x_train_np.shape != mask_train_np.shape or x_train_np.shape[0] != y_train_np.shape[0]:
        raise ValueError("Training tensors, masks and labels have incompatible shapes")

    has_validation = x_validation_np is not None
    if has_validation and (
        mask_validation_np is None
        or y_validation_np is None
        or x_validation_np.shape != mask_validation_np.shape
        or x_validation_np.shape[0] != y_validation_np.shape[0]
    ):
        raise ValueError("Validation arrays are incomplete or incompatible")

    seed_everything(seed, deterministic=args.deterministic)
    model = make_model(args).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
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
            indices = permutation[start:start + args.batch_size].to(device)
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

            count = batch_y.shape[0]
            weighted_loss += float(loss.detach().item()) * count
            samples_seen += count

        row = {"epoch": float(epoch), "train_loss": weighted_loss / samples_seen}
        if has_validation:
            row["validation_loss"] = evaluate_loss(
                model, x_validation, mask_validation, y_validation, args.batch_size
            )
        history.append(row)

    return model, history


def smoke_test_model(
    data: Prepared2026Data,
    campaign: CampaignData,
    plan: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    outer = prepare_inner_split(
        campaign.raw, campaign.observation_mask, data.feature_mask,
        campaign.labels, plan["train_indices"], plan["test_indices"],
    )
    count = min(2, outer["X_validation"].shape[0])
    x, mask, _ = to_device_arrays(
        outer["X_validation"][:count], outer["mask_validation"][:count],
        outer["y_validation"][:count], torch.device("cpu"),
    )
    model = make_model(args).cpu().eval()
    with torch.no_grad():
        logits = model(x, mask)
    if tuple(logits.shape) != (count, len(ROOT_CAUSES)) or not bool(torch.isfinite(logits).all()):
        raise ValueError(f"{campaign.name}: GRUOnly forward smoke test failed")
    print(
        f"{campaign.name}: {args.model} forward smoke test passed "
        f"({count} real samples, logits={tuple(logits.shape)})."
    )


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

    campaign_seed_offset = CAMPAIGN_SEED_OFFSET[campaign.name]

    for plan in plans:
        fold = plan["fold"]
        print(f"\n========== {campaign.name.upper()} OUTER FOLD {fold} ({args.model}) ==========")
        fold_dir = campaign_dir / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=False)

        curves: list[list[float]] = []
        weights: list[int] = []
        inner_details: list[dict[str, Any]] = []
        for split in plan["inner_splits"]:
            inner = prepare_inner_split(
                campaign.raw, campaign.observation_mask, data.feature_mask,
                campaign.labels, split["train_indices"], split["validation_indices"],
            )
            inner_seed = (
                args.seed + campaign_seed_offset + fold * 10000 + split["index"] * 100
            )
            _, history = fit_model(
                inner["X_train"], inner["mask_train"], inner["y_train"],
                args, device, inner_seed, args.max_epochs,
                inner["X_validation"], inner["mask_validation"], inner["y_validation"],
            )
            curve = [float(row["validation_loss"]) for row in history]
            curves.append(curve)
            weights.append(split["validation_cases"])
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
                    "model": args.model,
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
                f"validation={split['validation_cases']}, best loss={min(curve):.5f} "
                f"at epoch={best_epoch}"
            )

        curve_matrix = np.asarray(curves, dtype=np.float64)
        weight_array = np.asarray(weights, dtype=np.float64)
        mean_curve = np.average(curve_matrix, axis=0, weights=weight_array)
        variance = np.average(
            (curve_matrix - mean_curve[None, :]) ** 2,
            axis=0,
            weights=weight_array,
        )
        std_curve = np.sqrt(variance)
        selected_epoch = int(np.argmin(mean_curve) + 1)

        for epoch, (mean_loss, std_loss) in enumerate(zip(mean_curve, std_curve), start=1):
            selection_rows.append({
                "campaign": campaign.name,
                "model": args.model,
                "fold": fold,
                "epoch": epoch,
                "case_weighted_mean_inner_validation_loss": float(mean_loss),
                "case_weighted_std_inner_validation_loss": float(std_loss),
            })

        selection = {
            "campaign": campaign.name,
            "model": args.model,
            "fold": fold,
            "outer_test_repetition": fold,
            "inner_splits": inner_details,
            "inner_validation_case_weights": weights,
            "case_weighted_mean_validation_loss_by_epoch": mean_curve.tolist(),
            "case_weighted_std_validation_loss_by_epoch": std_curve.tolist(),
            "selected_epoch": selected_epoch,
            "selection_rule": "minimum validation-loss mean weighted by each inner validation split's case count",
        }
        write_json(fold_dir / "inner_epoch_selection.json", selection)
        print(f"Selected epoch count: {selected_epoch}")

        outer = prepare_inner_split(
            campaign.raw, campaign.observation_mask, data.feature_mask,
            campaign.labels, plan["train_indices"], plan["test_indices"],
        )
        final_seed = args.seed + campaign_seed_offset + fold * 10000 + 900
        final_model, final_history = fit_model(
            outer["X_train"], outer["mask_train"], outer["y_train"],
            args, device, final_seed, selected_epoch,
        )
        for row in final_history:
            outer_history_rows.append({
                "campaign": campaign.name, "model": args.model,
                "fold": fold, "seed": final_seed, **row,
            })

        final_model.eval()
        x_test, mask_test, y_test = to_device_arrays(
            outer["X_validation"], outer["mask_validation"],
            outer["y_validation"], device,
        )
        with torch.no_grad():
            logits_tensor = final_model(x_test, mask_test)
        logits = logits_tensor.detach().cpu().numpy().astype(np.float64)
        if not np.isfinite(logits).all():
            raise FloatingPointError(f"{campaign.name} fold {fold}: test logits are non-finite")

        y_true = y_test.detach().cpu().numpy()
        metrics = classification_metrics(y_true, logits, ROOT_CAUSES)
        metrics["majority_class_baseline_accuracy_top1"] = 1.0 / len(ROOT_CAUSES)
        prediction_rows = save_fold_predictions(
            fold_dir / "predictions.csv", fold, plan["test_rows"], y_true, logits, ROOT_CAUSES
        )
        all_prediction_rows.extend(prediction_rows)
        all_true.extend(y_true.tolist())
        all_logits.extend(logits.tolist())
        evaluated_case_ids.extend(row["case_id"] for row in plan["test_rows"])

        model_config = {
            "class": "GRUOnly",
            "model_variant": args.model,
            "input_channels_after_mask_concat": 10,
            "telemetry_channels": 5,
            "hidden_channels": args.hidden_channels,
            "classifier_width": (
                MODEL_CLASSIFIER_WIDTH[args.model]
                if MODEL_CLASSIFIER_WIDTH[args.model] is not None
                else max(args.hidden_channels // 2, 8)
            ),
            "num_classes": len(ROOT_CAUSES),
            "dropout": args.dropout,
            "parameter_count": sum(parameter.numel() for parameter in final_model.parameters()),
            "class_order": list(ROOT_CAUSES),
            "node_order": list(NODES),
            "channel_order": list(CHANNELS),
            "graph_message_passing": False,
        }
        checkpoint = {
            "format_version": 1,
            "model_state_dict": {
                name: tensor.detach().cpu()
                for name, tensor in final_model.state_dict().items()
            },
            "model_config": model_config,
            "campaign": campaign.name,
            "fold": fold,
            "selected_epochs": selected_epoch,
            "seed": final_seed,
            "class_order": list(ROOT_CAUSES),
            "node_order": list(NODES),
            "channel_order": list(CHANNELS),
            "outer_normalization": {
                "medians": outer["medians"].tolist(),
                "means": outer["means"].tolist(),
                "scales": outer["scales"].tolist(),
            },
            "evaluation_window": "injection-60s through injection+59s",
        }
        torch.save(checkpoint, fold_dir / "model.pt")
        write_json(fold_dir / "metrics.json", metrics)
        write_json(fold_dir / "outer_training_history.json", final_history)

        fold_results[str(fold)] = {
            "selected_epochs": selected_epoch,
            "outer_test_cases": len(plan["test_rows"]),
            "metrics": metrics,
            "checkpoint": f"{campaign.name}/fold_{fold}/model.pt",
            "predictions": f"{campaign.name}/fold_{fold}/predictions.csv",
        }
        print(
            f"Outer test: top1={metrics['accuracy_top1']:.3f}, "
            f"macro-F1={metrics['macro_f1']:.3f}, "
            f"top3={metrics['accuracy_top3']:.3f}, "
            f"MRR={metrics['mean_reciprocal_rank']:.3f}"
        )

    if len(evaluated_case_ids) != len(set(evaluated_case_ids)):
        raise ValueError(f"{campaign.name}: an outer-test case was evaluated more than once")
    expected_cases = len(campaign.rows) if len(plans) == len(campaign.repetitions) else sum(
        len(plan["test_rows"]) for plan in plans
    )
    if len(evaluated_case_ids) != expected_cases:
        raise ValueError(
            f"{campaign.name}: evaluated {len(evaluated_case_ids)} cases, expected {expected_cases}"
        )

    save_csv(
        campaign_dir / "inner_validation_history.csv",
        ["campaign", "model", "fold", "inner_split", "inner_train_repetitions",
         "inner_validation_repetitions", "seed", "epoch", "train_loss", "validation_loss"],
        inner_history_rows,
    )
    save_csv(
        campaign_dir / "inner_epoch_selection.csv",
        ["campaign", "model", "fold", "epoch", "case_weighted_mean_inner_validation_loss",
         "case_weighted_std_inner_validation_loss"],
        selection_rows,
    )
    save_csv(
        campaign_dir / "outer_training_history.csv",
        ["campaign", "model", "fold", "seed", "epoch", "train_loss"],
        outer_history_rows,
    )
    save_csv(
        campaign_dir / "all_outer_test_predictions.csv",
        list(all_prediction_rows[0].keys()),
        all_prediction_rows,
    )

    aggregate = classification_metrics(
        np.asarray(all_true, dtype=np.int64), np.asarray(all_logits, dtype=np.float64), ROOT_CAUSES
    )
    aggregate["majority_baseline_accuracy_top1"] = 1.0 / len(ROOT_CAUSES)
    aggregate["evaluation_protocol"] = (
        "Pooled out-of-fold predictions. Every case in each selected outer fold is tested once; "
        "no case contributes to its own training or epoch-selection split."
    )
    aggregate["evaluated_case_ids_are_unique"] = True
    result = {
        "status": "COMPLETED",
        "model": args.model,
        "parameter_count": EXPECTED_PARAMETERS[args.model],
        "campaign": campaign.name,
        "folds_completed": [plan["fold"] for plan in plans],
        "evaluation_cases": len(all_true),
        "fold_results": fold_results,
        "pooled_out_of_fold_metrics": aggregate,
    }
    write_json(campaign_dir / "results.json", result)
    print(f"\n{campaign.name} {args.model} pooled out-of-fold metrics:")
    print(json.dumps(aggregate, indent=2))
    return result


def run(args: argparse.Namespace) -> Path | None:
    data = load_prepared_data(Path(args.data_dir))
    campaign_names = ("anomaly", "failure") if args.campaign == "both" else (args.campaign,)
    if "anomaly" in campaign_names and not args.allow_unassessed_anomaly_cases:
        raise ValueError(
            "Anomaly training requires --allow-unassessed-anomaly-cases. "
            "The source reports 50 silent anomaly cases but does not identify them; "
            "all 300 will be retained. No cases are excluded automatically."
        )

    plans_by_campaign: dict[str, list[dict[str, Any]]] = {}
    for name in campaign_names:
        campaign = data.campaigns[name]
        folds = args.folds if args.folds is not None else list(campaign.repetitions)
        if any(fold not in campaign.repetitions for fold in folds):
            raise ValueError(f"{name}: invalid fold list {folds}")
        plans = [build_fold_plan(data, campaign, fold) for fold in folds]
        plans_by_campaign[name] = plans
        smoke_test_model(data, campaign, plans[0], args)
        print(
            f"{name}: cases={len(campaign.rows)}, folds={folds}, "
            f"inner grouped folds={INNER_FOLDS}"
        )
        for plan in plans:
            inner_sizes = [
                f"{split['train_cases']}/{split['validation_cases']}"
                for split in plan["inner_splits"]
            ]
            print(
                f"  Fold {plan['fold']}: train={len(plan['train_rows'])}, "
                f"test={len(plan['test_rows'])}; inner train/validation={', '.join(inner_sizes)}"
            )

    if args.dry_run:
        print("DRY RUN PASSED: data, parameter count, folds, and real-sample forward pass validated.")
        print("No training was run and no experiment output was written.")
        return None

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.set_num_threads(args.threads)

    output_root = Path(args.output_dir).expanduser()
    if not output_root.is_absolute():
        output_root = REPO_ROOT / output_root
    run_dir = unique_run_dir(output_root.resolve())

    sample_model = make_model(args)
    model_config = {
        "class": "GRUOnly",
        "variant": args.model,
        "parameter_count": sum(parameter.numel() for parameter in sample_model.parameters()),
        "hidden_channels": args.hidden_channels,
        "classifier_width": (
            MODEL_CLASSIFIER_WIDTH[args.model]
            if MODEL_CLASSIFIER_WIDTH[args.model] is not None
            else max(args.hidden_channels // 2, 8)
        ),
        "input_channels_after_mask_concat": 10,
        "num_classes": len(ROOT_CAUSES),
        "dropout": args.dropout,
        "graph_message_passing": False,
        "class_order": list(ROOT_CAUSES),
        "node_order": list(NODES),
        "channel_order": list(CHANNELS),
    }
    config = {
        "arguments": vars(args),
        "model": model_config,
        "optimizer": {
            "name": "AdamW",
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "gradient_clip_norm": 1.0,
            "batch_size": args.batch_size,
        },
        "loss": "CrossEntropyLoss on raw logits",
        "validation_protocol": (
            "Same 2026 split planner and seed schedule as MaskedGRUGNN: outer held-out "
            "repetition/group, three disjoint inner validation groups, train-only imputation "
            "and normalization, case-weighted mean inner validation loss for epoch selection, "
            "fresh final refit on all outer-training cases, and one untouched outer test."
        ),
        "comparison_contract": {
            "masked_gru_gnn_seed": args.seed,
            "same_outer_and_inner_splits": True,
            "same_fold_local_preprocessing": True,
            "same_optimizer_and_training_hyperparameters": True,
            "same_inner_and_final_seed_schedule": True,
            "reference_masked_run_paths": [
                "ai/data/experiments/gru_gnn_masked_2026_anomaly/20261226T174557Z",
                "ai/data/experiments/gru_gnn_masked_2026_failure/20261226T153414Z",
            ],
        },
        "campaigns_kept_separate": True,
        "anomaly_silent_case_policy": (
            "All 300 anomaly cases retained, including the 50 author-reported silent cases "
            "whose individual identities are not published. Explicit CLI acknowledgement used."
            if "anomaly" in campaign_names else "Not applicable to failure-only run."
        ),
        "evaluation_window": "injection-60s through injection+59s; offline window-based diagnosis",
        "device": str(device),
        "seed": args.seed,
        "inner_fold_count": INNER_FOLDS,
    }
    write_json(run_dir / "run_config.json", config)
    hashes = collect_input_hashes(data)
    write_json(run_dir / "input_sha256.json", hashes)
    write_json(
        run_dir / "fold_plans.json",
        {
            name: {str(plan["fold"]): serialize_plan(plan) for plan in plans}
            for name, plans in plans_by_campaign.items()
        },
    )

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
        "campaigns": list(campaign_names),
        "model": args.model,
        "model_parameter_count": EXPECTED_PARAMETERS[args.model],
        "run_status": "RUNNING",
    }
    write_json(run_dir / "run_metadata.json", metadata)

    campaign_results = {}
    for name in campaign_names:
        campaign_results[name] = run_campaign(
            data, data.campaigns[name], plans_by_campaign[name], run_dir, args, device
        )

    root_results = {
        "status": "COMPLETED",
        "run_dir": str(run_dir),
        "model": args.model,
        "parameter_count": EXPECTED_PARAMETERS[args.model],
        "campaigns_kept_separate": True,
        "campaign_results": campaign_results,
        "prepared_data_was_read_only": True,
        "masked_gru_gnn_experiments_were_read_only": True,
    }
    write_json(run_dir / "results.json", root_results)
    metadata["run_finished_utc"] = datetime.now(timezone.utc).isoformat()
    metadata["run_status"] = "COMPLETED"
    write_json(run_dir / "run_metadata.json", metadata)
    print(f"\n========== RUN COMPLETED ({args.model}) ==========")
    print(f"Run artifacts: {run_dir}")
    print("Prepared data and all existing experiment outputs were read-only.")
    return run_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train GRU-only 2026 baselines with the same nested grouped-CV protocol as MaskedGRUGNN."
    )
    parser.add_argument(
        "--data-dir",
        default="ai/data/processed/online_boutique_2026/20261225T230336Z",
    )
    parser.add_argument(
        "--model", required=True,
        choices=("gru_only", "gru_only_matched"),
        help="GRU-only baseline: hidden32/4,801 params or parameter-matched hidden53/11,269 params.",
    )
    parser.add_argument("--campaign", choices=("anomaly", "failure", "both"), default="both")
    parser.add_argument("--folds", type=int, nargs="+", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--deterministic", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--allow-unassessed-anomaly-cases", action="store_true",
        help="Acknowledge that 50 silent anomaly IDs are unknown; retain all 300 cases.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.max_epochs <= 0 or args.batch_size <= 0 or args.learning_rate <= 0:
        parser.error("epochs, batch size, and learning rate must be positive")
    if args.weight_decay < 0:
        parser.error("weight decay cannot be negative")
    if not 0 <= args.dropout < 1:
        parser.error("dropout must be in [0,1)")
    if args.threads <= 0:
        parser.error("threads must be positive")
    if args.folds is not None and (any(f <= 0 for f in args.folds) or len(set(args.folds)) != len(args.folds)):
        parser.error("folds must be positive and unique")
    args.folds = sorted(args.folds) if args.folds is not None else None
    if args.output_dir is None:
        args.output_dir = f"ai/data/experiments/{args.model}_2026"
    args.hidden_channels = MODEL_HIDDEN_WIDTH[args.model]
    return args


def main() -> int:
    args = build_parser()
    try:
        run(args)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
