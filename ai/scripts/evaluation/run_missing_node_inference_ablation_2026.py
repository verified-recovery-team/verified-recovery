#!/usr/bin/env python3
"""Paired inference-time ablation of dynamic missing-node masking."""

import csv
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.models.gru_gnn import GRUGNN
from ai.models.gru_gnn_masked import MaskedGRUGNN
from ai.scripts.training.train_gru_gnn import (
    classification_metrics,
    prepare_inner_split,
    to_device_arrays,
)
from ai.scripts.training.train_gru_gnn_masked_2026 import (
    ROOT_CAUSES,
    load_prepared_data,
    build_fold_plan,
)

BASE = Path("ai/data/experiments")
FOLDER = "gru_gnn_masked_2026_multiseed"
SEEDS = (17, 42, 123, 2027)
CAMPAIGNS = {"anomaly": 300, "failure": 100}
METRICS = (
    "accuracy_top1",
    "macro_f1",
    "accuracy_top3",
    "mean_reciprocal_rank",
)

torch.set_num_threads(4)
device = torch.device("cpu")

data = load_prepared_data(
    Path("ai/data/processed/online_boutique_2026/20261225T230336Z")
)

assert not data.feature_mask[10].any(), "Redis unexpectedly has available features"

per_seed = []
case_rows = []
warnings = []
reference_ids = {}

for seed in SEEDS:
    seed_root = BASE / FOLDER / f"seed_{seed}"

    for campaign_name, expected_cases in CAMPAIGNS.items():
        result_paths = sorted(seed_root.glob(f"*/{campaign_name}/results.json"))
        assert len(result_paths) == 1, (
            f"Expected one completed run: seed={seed}, campaign={campaign_name}"
        )

        campaign_dir = result_paths[0].parent
        run_dir = campaign_dir.parent
        stored_result = json.loads(result_paths[0].read_text())
        run_config = json.loads((run_dir / "run_config.json").read_text())
        metadata_path = run_dir / "run_metadata.json"
        metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}

        assert stored_result["status"] == "COMPLETED"
        assert stored_result["evaluation_cases"] == expected_cases

        model_config = run_config["model"]
        adjacency = torch.from_numpy(data.adjacency.copy()).float()

        model_args = {
            "adjacency": adjacency,
            "input_channels": 10,
            "hidden_channels": model_config["hidden_channels"],
            "num_classes": len(ROOT_CAUSES),
            "dropout": model_config["dropout"],
            "num_graph_layers": model_config["graph_layers"],
        }

        masked_model = MaskedGRUGNN(**model_args).cpu().eval()
        static_model = GRUGNN(**model_args).cpu().eval()

        all_true = []
        all_masked_logits = []
        all_static_logits = []
        evaluated_ids = set()

        print(f"\n===== SEED {seed} | {campaign_name} =====")

        campaign = data.campaigns[campaign_name]

        for fold in campaign.repetitions:
            fold_dir = campaign_dir / f"fold_{fold}"
            checkpoint_path = fold_dir / "model.pt"
            assert checkpoint_path.is_file(), f"Missing checkpoint: {checkpoint_path}"

            checkpoint = torch.load(
                checkpoint_path, map_location="cpu", weights_only=False
            )
            state = checkpoint["model_state_dict"]

            # Same learned parameters, buffers and graph for both forward paths.
            masked_model.load_state_dict(state, strict=True)
            static_model.load_state_dict(state, strict=True)

            plan = build_fold_plan(data, campaign, fold)

            outer = prepare_inner_split(
                campaign.raw,
                campaign.observation_mask,
                data.feature_mask,
                campaign.labels,
                plan["train_indices"],
                plan["test_indices"],
            )

            x, mask, y = to_device_arrays(
                outer["X_validation"],
                outer["mask_validation"],
                outer["y_validation"],
                device,
            )

            # Redis is structurally unavailable in all these samples.
            assert not mask[:, :, 10, :].any(), (
                f"Unexpected Redis observations: seed={seed}, "
                f"{campaign_name}, fold={fold}"
            )

            with torch.inference_mode():
                masked_logits = masked_model(x, mask).numpy().astype(np.float64)
                static_logits = static_model(x, mask).numpy().astype(np.float64)

            assert np.isfinite(masked_logits).all()
            assert np.isfinite(static_logits).all()

            labels = y.numpy()
            case_ids = [row["case_id"] for row in plan["test_rows"]]
            assert len(case_ids) == len(labels)
            assert not (evaluated_ids & set(case_ids))
            evaluated_ids.update(case_ids)

            all_true.extend(labels.tolist())
            all_masked_logits.extend(masked_logits.tolist())
            all_static_logits.extend(static_logits.tolist())

            masked_pred = masked_logits.argmax(axis=1)
            static_pred = static_logits.argmax(axis=1)

            for i, row in enumerate(plan["test_rows"]):
                true_index = int(labels[i])
                case_rows.append({
                    "seed": seed,
                    "campaign": campaign_name,
                    "fold": fold,
                    "case_id": row["case_id"],
                    "true_root_cause": ROOT_CAUSES[true_index],
                    "masked_prediction": ROOT_CAUSES[int(masked_pred[i])],
                    "static_prediction": ROOT_CAUSES[int(static_pred[i])],
                    "masked_correct": bool(masked_pred[i] == true_index),
                    "static_correct": bool(static_pred[i] == true_index),
                })

            print(f"Fold {fold}: {len(case_ids)} cases evaluated")

        assert len(evaluated_ids) == expected_cases

        ids_key = campaign_name
        if ids_key not in reference_ids:
            reference_ids[ids_key] = evaluated_ids
        else:
            assert evaluated_ids == reference_ids[ids_key], (
                f"Test case mismatch for {seed}, {campaign_name}"
            )

        y_all = np.asarray(all_true, dtype=np.int64)
        masked_array = np.asarray(all_masked_logits, dtype=np.float64)
        static_array = np.asarray(all_static_logits, dtype=np.float64)

        masked_metrics = classification_metrics(y_all, masked_array, ROOT_CAUSES)
        static_metrics = classification_metrics(y_all, static_array, ROOT_CAUSES)

        stored_metrics = stored_result["pooled_out_of_fold_metrics"]
        differences = {
            metric: abs(masked_metrics[metric] - stored_metrics[metric])
            for metric in METRICS
        }
        max_difference = max(differences.values())

        if max_difference > 1e-5:
            warnings.append(
                f"Stored-vs-recomputed masked metrics differ: "
                f"seed={seed}, campaign={campaign_name}, "
                f"max_delta={max_difference:.8g}"
            )

        training_device = metadata.get("device", run_config.get("device", "unknown"))

        for mode, metrics in (
            ("masked_dynamic", masked_metrics),
            ("static_graph_no_mask", static_metrics),
        ):
            row = {
                "model_mode": mode,
                "seed": seed,
                "campaign": campaign_name,
                "training_device": training_device,
                "evaluation_device": "cpu",
                "masked_reproduction_max_abs_delta": max_difference,
            }
            row.update({metric: metrics[metric] for metric in METRICS})
            per_seed.append(row)

        changed = int(np.sum(masked_array.argmax(axis=1) != static_array.argmax(axis=1)))
        masked_correct = int(np.sum(masked_array.argmax(axis=1) == y_all))
        static_correct = int(np.sum(static_array.argmax(axis=1) == y_all))

        print(
            f"PASS: {seed} {campaign_name} | "
            f"masked top1={masked_metrics['accuracy_top1']:.4f} | "
            f"static top1={static_metrics['accuracy_top1']:.4f} | "
            f"changed predictions={changed}/{expected_cases}"
        )

# New, unique output directory.
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
out = BASE / "missing_node_inference_ablation_2026" / stamp
out.mkdir(parents=True, exist_ok=False)


def write_csv(path, rows):
    assert rows
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


write_csv(out / "per_seed_metrics.csv", per_seed)
write_csv(out / "paired_case_predictions.csv", case_rows)

summary = []
paired_differences = []

for campaign in CAMPAIGNS:
    for mode in ("masked_dynamic", "static_graph_no_mask"):
        group = [
            row for row in per_seed
            if row["campaign"] == campaign and row["model_mode"] == mode
        ]
        result = {
            "campaign": campaign,
            "model_mode": mode,
            "seed_count": len(group),
        }
        for metric in METRICS:
            values = [row[metric] for row in group]
            result[f"{metric}_mean"] = statistics.mean(values)
            result[f"{metric}_sd"] = statistics.stdev(values)
        summary.append(result)

    for seed in SEEDS:
        masked = next(
            row for row in per_seed
            if row["seed"] == seed and row["campaign"] == campaign
            and row["model_mode"] == "masked_dynamic"
        )
        static = next(
            row for row in per_seed
            if row["seed"] == seed and row["campaign"] == campaign
            and row["model_mode"] == "static_graph_no_mask"
        )
        row = {"seed": seed, "campaign": campaign}
        for metric in METRICS:
            row[f"{metric}_static_minus_masked"] = (
                static[metric] - masked[metric]
            )
        paired_differences.append(row)

write_csv(out / "summary_mean_std.csv", summary)
write_csv(out / "paired_seed_differences.csv", paired_differences)

report = [
    "# 2026 Missing-Node Masking: Inference-Time Ablation",
    "",
    f"Generated UTC: {stamp}",
    "Dataset: Online Boutique 2026, 400 cases.",
    f"Seeds: {', '.join(map(str, SEEDS))}.",
    "Evaluation device: CPU.",
    "All comparisons use the same trained MaskedGRUGNN checkpoint weights,",
    "the same fold-local preprocessing, and the same held-out test cases.",
    "",
    "## Method",
    "",
    "- Masked mode: MaskedGRUGNN applies sample-specific node and edge masking.",
    "- Static mode: the identical checkpoint weights are loaded into GRUGNN,",
    "  which uses the full static graph without dynamic node/edge masking.",
    "- No training or parameter updates occur during this ablation.",
    "",
    "This measures the direct effect of enabling missing-node masking at inference.",
    "It is NOT a separately trained standard-GRUGNN baseline and does not measure",
    "the effect of masking on optimization or model training.",
    "",
    "## Results",
    "",
    "| Campaign | Mode | Top-1 mean ± SD | Macro-F1 mean ± SD | Top-3 mean ± SD | MRR mean ± SD |",
    "|---|---|---:|---:|---:|---:|",
]

for row in summary:
    def pct(metric):
        return (
            f"{100 * row[metric + '_mean']:.2f}% ± "
            f"{100 * row[metric + '_sd']:.2f}%"
        )

    mrr = (
        f"{row['mean_reciprocal_rank_mean']:.4f} ± "
        f"{row['mean_reciprocal_rank_sd']:.4f}"
    )
    report.append(
        f"| {row['campaign']} | {row['model_mode']} | "
        f"{pct('accuracy_top1')} | {pct('macro_f1')} | "
        f"{pct('accuracy_top3')} | {mrr} |"
    )

report += [
    "",
    "## Files",
    "",
    "- per_seed_metrics.csv: all seed-level model-mode metrics.",
    "- summary_mean_std.csv: descriptive four-seed summary.",
    "- paired_seed_differences.csv: same-seed metric differences.",
    "- paired_case_predictions.csv: case-level paired predictions.",
    "",
    "## Reproducibility check",
    "",
    "Each masked-mode recomputation was compared with the original stored",
    "pooled metrics. See per_seed_metrics.csv for the maximum absolute delta.",
    "",
]

(out / "REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
(out / "warnings.json").write_text(json.dumps(warnings, indent=2) + "\n")

print("\nINFERENCE ABLATION COMPLETED")
print("Seed/campaign comparisons:", len(per_seed))
print("Case-level predictions:", len(case_rows))
print("Output:", out)
print("Report:", out / "REPORT.md")

if warnings:
    print("\nWARNINGS:")
    for warning in warnings:
        print(warning)
else:
    print("Stored masked metrics reproduce within tolerance.")
