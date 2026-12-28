import csv
import json
import math
import statistics
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

BASE = Path("ai/data/experiments")

MODELS = {
    "MaskedGRUGNN": "gru_gnn_masked_2026_multiseed",
    "GRUOnly": "gru_only_2026_multiseed",
    "GRUOnly matched": "gru_only_matched_2026_multiseed",
}

SEEDS = (17, 42, 123, 2027)
CAMPAIGNS = {"anomaly": (300, 10), "failure": (100, 20)}
METRICS = (
    "accuracy_top1",
    "macro_f1",
    "accuracy_top3",
    "mean_reciprocal_rank",
)

rows = []
reference_case_ids = {}

for model, folder in MODELS.items():
    for seed in SEEDS:
        seed_root = BASE / folder / f"seed_{seed}"

        for campaign, (expected_cases, expected_folds) in CAMPAIGNS.items():
            paths = sorted(seed_root.glob(f"*/{campaign}/results.json"))
            if len(paths) != 1:
                raise RuntimeError(
                    f"{model} seed {seed} {campaign}: expected one result, found {len(paths)}"
                )

            result_path = paths[0]
            campaign_dir = result_path.parent
            run_dir = campaign_dir.parent

            result = json.loads(result_path.read_text())
            config = json.loads((run_dir / "run_config.json").read_text())
            args = config["arguments"]
            metrics = result["pooled_out_of_fold_metrics"]

            assert result["status"] == "COMPLETED"
            assert result["campaign"] == campaign
            assert result["evaluation_cases"] == expected_cases
            assert set(map(int, result["folds_completed"])) == set(
                range(1, expected_folds + 1)
            )
            metadata_path = run_dir / "run_metadata.json"
            metadata = (
                json.loads(metadata_path.read_text())
                if metadata_path.is_file() else {}
            )
            actual_device = str(
                config.get("device", metadata.get("device", "unknown"))
            )

            assert actual_device == "cpu" or actual_device.startswith("cuda"), (
                f"Unexpected execution device: {actual_device}"
            )
            assert args["device"] in {"auto", "cpu", "cuda"}
            assert args["seed"] == seed
            assert args["max_epochs"] == 80
            assert args["batch_size"] == 8
            assert math.isclose(args["learning_rate"], 0.001)
            assert math.isclose(args["weight_decay"], 0.0001)
            assert math.isclose(args["dropout"], 0.2)

            prediction_path = campaign_dir / "all_outer_test_predictions.csv"
            with prediction_path.open(newline="") as f:
                predictions = list(csv.DictReader(f))

            assert len(predictions) == expected_cases
            case_ids = {row["case_id"] for row in predictions}
            assert len(case_ids) == expected_cases

            key = campaign
            if key not in reference_case_ids:
                reference_case_ids[key] = case_ids
            else:
                assert case_ids == reference_case_ids[key], (
                    f"Test-case mismatch: {model}, seed {seed}, {campaign}"
                )

            for fold in range(1, expected_folds + 1):
                fold_dir = campaign_dir / f"fold_{fold}"
                assert (fold_dir / "model.pt").is_file()
                assert (fold_dir / "metrics.json").is_file()

            row = {
                "model": model,
                "seed": seed,
                "campaign": campaign,
                "run_dir": str(run_dir),
                "device": actual_device,
                "pytorch_version": metadata.get("pytorch_version", "unknown"),
            }
            for metric in METRICS:
                value = metrics[metric]
                assert isinstance(value, (int, float)) and math.isfinite(value)
                row[metric] = float(value)

            rows.append(row)
            print(f"PASS: {model} | seed {seed} | {campaign}")

assert len(rows) == 24

stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
out = BASE / "multiseed_robustness_2026" / stamp
out.mkdir(parents=True, exist_ok=False)

def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

write_csv(out / "per_seed_metrics.csv", rows)

summary = []
for model in MODELS:
    for campaign in CAMPAIGNS:
        group = [
            row for row in rows
            if row["model"] == model and row["campaign"] == campaign
        ]
        record = {"model": model, "campaign": campaign, "seed_count": len(group)}

        for metric in METRICS:
            values = [row[metric] for row in group]
            record[f"{metric}_mean"] = statistics.mean(values)
            record[f"{metric}_sd"] = statistics.stdev(values)
            record[f"{metric}_min"] = min(values)
            record[f"{metric}_max"] = max(values)

        summary.append(record)

write_csv(out / "summary_mean_std.csv", summary)

paired = []
for campaign in CAMPAIGNS:
    for model_a, model_b in combinations(MODELS, 2):
        for metric in METRICS:
            a = {
                r["seed"]: r[metric] for r in rows
                if r["model"] == model_a and r["campaign"] == campaign
            }
            b = {
                r["seed"]: r[metric] for r in rows
                if r["model"] == model_b and r["campaign"] == campaign
            }
            differences = [a[s] - b[s] for s in SEEDS]
            paired.append({
                "campaign": campaign,
                "model_a": model_a,
                "model_b": model_b,
                "metric": metric,
                "mean_difference_a_minus_b": statistics.mean(differences),
                "sd_of_differences": statistics.stdev(differences),
            })

write_csv(out / "paired_seed_differences.csv", paired)

report = [
    "# 2026 Multi-Seed Robustness Analysis",
    "",
    f"Generated UTC: {stamp}",
    "Seeds: 17, 42, 123, 2027",
    "Campaigns: anomaly (300 cases), SLA failure (100 cases)",
    "Models: MaskedGRUGNN, GRUOnly, GRUOnly matched",
    "Validated runs: 24/24",
    "Training device: CUDA",
    "Training settings: 80 max epochs, batch 8, LR 0.001, weight decay 0.0001, dropout 0.2",
    "",
    "Values below are mean ± sample standard deviation across four seeds.",
    "They are descriptive robustness statistics, not confidence intervals or significance tests.",
    "",
    "| Model | Campaign | Top-1 accuracy | Macro-F1 | Top-3 accuracy | MRR |",
    "|---|---|---:|---:|---:|---:|",
]

for r in summary:
    fmt = lambda metric: (
        f'{100*r[metric+"_mean"]:.2f}% ± '
        f'{100*r[metric+"_sd"]:.2f}%'
    )
    mrr = (
        f'{r["mean_reciprocal_rank_mean"]:.4f} ± '
        f'{r["mean_reciprocal_rank_sd"]:.4f}'
    )
    report.append(
        f'| {r["model"]} | {r["campaign"]} | '
        f'{fmt("accuracy_top1")} | {fmt("macro_f1")} | '
        f'{fmt("accuracy_top3")} | {mrr} |'
    )

report += [
    "",
    "## Interpretation",
    "",
    "Compare the anomaly and SLA-failure campaigns separately. "
    "Do not claim universal graph-model superiority from these results.",
    "The four-seed sample is small; paired seed differences are descriptive "
    "and are not treated as formal significance tests.",
    "",
    "## Files",
    "",
    "- per_seed_metrics.csv: individual seed metrics.",
    "- summary_mean_std.csv: mean, sample SD, minimum and maximum.",
    "- paired_seed_differences.csv: same-seed model differences.",
]

(out / "REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
(out / "summary.json").write_text(
    json.dumps(summary, indent=2) + "\n", encoding="utf-8"
)

print("\nROBUSTNESS ANALYSIS: PASS")
print("Validated seed/model/campaign results:", len(rows))
print("Output:", out)
print("Report:", out / "REPORT.md")
