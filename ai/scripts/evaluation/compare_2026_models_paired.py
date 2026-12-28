#!/usr/bin/env python3
"""Paired, outer-fold-clustered comparison of the 2026 RCA model predictions.

Reads existing experiment artifacts only. Writes a new comparison report folder.
The fold-level sign-flip tests are exploratory because outer-CV training sets overlap.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT_CAUSES = [
    "checkoutservice",
    "currencyservice",
    "emailservice",
    "productcatalogservice",
    "recommendationservice",
]
MODELS = {
    "masked_gnn": {
        "label": "MaskedGRUGNN",
        "root": Path("ai/data/experiments/gru_gnn_masked_2026"),
        "roots": {
            "anomaly": Path("ai/data/experiments/gru_gnn_masked_2026_anomaly"),
            "failure": Path("ai/data/experiments/gru_gnn_masked_2026_failure"),
        },
        "runs": {
            "anomaly": "20261226T174557Z",
            "failure": "20261226T153414Z",
        },
    },
    "gru_only": {
        "label": "GRU-only (4,801 params)",
        "root": Path("ai/data/experiments/gru_only_2026"),
        "runs": {"anomaly": "20261226T200234Z", "failure": "20261226T200234Z"},
    },
    "gru_only_matched": {
        "label": "Parameter-matched GRU (11,269 params)",
        "root": Path("ai/data/experiments/gru_only_matched_2026"),
        "runs": {"anomaly": "20261226T230401Z", "failure": "20261226T230401Z"},
    },
}
PAIRS = [
    ("masked_gnn", "gru_only"),
    ("masked_gnn", "gru_only_matched"),
    ("gru_only", "gru_only_matched"),
]


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No prediction rows in {path}")
    return rows


def confusion_matrix(rows: list[dict[str, str]]) -> np.ndarray:
    idx = {name: i for i, name in enumerate(ROOT_CAUSES)}
    cm = np.zeros((len(ROOT_CAUSES), len(ROOT_CAUSES)), dtype=np.int64)
    for row in rows:
        cm[idx[row["true_class"]], idx[row["predicted_class"]]] += 1
    return cm


def metrics_from_rows(rows: list[dict[str, str]]) -> dict[str, float]:
    truth = [r["true_class"] for r in rows]
    pred = [r["predicted_class"] for r in rows]
    ranks = [int(r["true_class_rank"]) for r in rows]
    top3 = [r["true_class"] in r["ranked_classes"].split(" > ")[:3] for r in rows]
    cm = confusion_matrix(rows)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    denom = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return {
        "n_cases": float(len(rows)),
        "accuracy_top1": float(np.mean(np.asarray(truth) == np.asarray(pred))),
        "accuracy_top3": float(np.mean(top3)),
        "mean_reciprocal_rank": float(np.mean(1.0 / np.asarray(ranks, dtype=np.float64))),
        "macro_f1": float(np.mean(f1)),
    }


def metrics_from_confusions(cms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized top-1 accuracy and macro-F1 for [bootstrap, class, class] CMs."""
    totals = cms.sum(axis=(1, 2)).astype(np.float64)
    tp = np.diagonal(cms, axis1=1, axis2=2).astype(np.float64)
    fp = cms.sum(axis=1).astype(np.float64) - tp
    fn = cms.sum(axis=2).astype(np.float64) - tp
    denom = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    accuracy = np.divide(tp.sum(axis=1), totals, out=np.zeros_like(totals), where=totals > 0)
    return accuracy, f1.mean(axis=1)


def validate_predictions(rows: list[dict[str, str]], model_key: str, campaign: str) -> dict[str, dict[str, str]]:
    by_id: dict[str, dict[str, str]] = {}
    for row in rows:
        case_id = row["case_id"]
        if case_id in by_id:
            raise ValueError(f"{model_key}/{campaign}: duplicate case_id {case_id}")
        if row["true_class"] not in ROOT_CAUSES or row["predicted_class"] not in ROOT_CAUSES:
            raise ValueError(f"Unexpected class in {model_key}/{campaign}/{case_id}")
        ranking = row["ranked_classes"].split(" > ")
        if ranking != list(dict.fromkeys(ranking)) or set(ranking) != set(ROOT_CAUSES):
            raise ValueError(f"Invalid class ranking for {model_key}/{campaign}/{case_id}: {ranking}")
        if ranking[0] != row["predicted_class"]:
            raise ValueError(f"Top-ranked class disagrees with prediction for {case_id}")
        if int(row["true_class_rank"]) != ranking.index(row["true_class"]) + 1:
            raise ValueError(f"true_class_rank mismatch for {case_id}")
        if int(row["correct_top1"]) != int(row["true_class"] == row["predicted_class"]):
            raise ValueError(f"correct_top1 mismatch for {case_id}")
        if int(row["true_index"]) != ROOT_CAUSES.index(row["true_class"]):
            raise ValueError(f"true_index mismatch for {case_id}")
        if int(row["predicted_index"]) != ROOT_CAUSES.index(row["predicted_class"]):
            raise ValueError(f"predicted_index mismatch for {case_id}")
        by_id[case_id] = row
    return by_id


def config_arguments(path: Path) -> dict[str, Any]:
    cfg = read_json(path)
    args = cfg.get("arguments")
    if not isinstance(args, dict):
        raise ValueError(f"Missing arguments object in {path}")
    return args


def sign_flip_pvalue(differences: np.ndarray, rng: np.random.Generator) -> tuple[float, str]:
    """Two-sided sign-flip test on paired outer-fold metric differences."""
    d = np.asarray(differences, dtype=np.float64)
    observed = abs(float(d.mean()))
    n = len(d)
    if n <= 16:
        signs = np.asarray(list(itertools.product((-1.0, 1.0), repeat=n)), dtype=np.float64)
        permuted = np.abs(signs @ d / n)
        p = float(np.mean(permuted >= observed - 1e-15))
        return p, f"exact fold sign-flip ({2**n} assignments)"
    count = 200_000
    signs = rng.choice(np.array([-1.0, 1.0]), size=(count, n))
    permuted = np.abs(signs @ d / n)
    p = float((np.count_nonzero(permuted >= observed - 1e-15) + 1) / (count + 1))
    return p, f"Monte Carlo fold sign-flip ({count} draws)"


def holm_adjust(p_values: list[float]) -> list[float]:
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (m - rank) * p_values[index])
        running = max(running, value)
        adjusted[index] = running
    return adjusted


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--bootstrap", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261226)
    args = parser.parse_args()
    repo = args.repo.resolve()
    rng = np.random.default_rng(args.seed)

    # Require the same primary training controls for all three architectures.
    config_values: dict[str, dict[str, Any]] = {}
    for model_key, spec in MODELS.items():
        run_id = spec["runs"]["anomaly"]
        cfg_root = spec.get("roots", {}).get("anomaly", spec["root"])
        cfg_path = repo / cfg_root / run_id / "run_config.json"
        config_values[model_key] = config_arguments(cfg_path)
    shared_fields = ("seed", "max_epochs", "batch_size", "learning_rate", "weight_decay", "dropout")
    shared_config = {field: config_values["masked_gnn"].get(field) for field in shared_fields}
    for model_key, values in config_values.items():
        observed = {field: values.get(field) for field in shared_fields}
        if observed != shared_config:
            raise ValueError(f"Training configuration mismatch for {model_key}: {observed} != {shared_config}")
    if shared_config["seed"] != args.seed:
        raise ValueError(f"Expected common training seed {args.seed}, found {shared_config['seed']}")

    model_rows: dict[str, dict[str, dict[str, dict[str, str]]]] = {}
    model_results: dict[str, dict[str, dict[str, Any]]] = {}
    model_fold_cms: dict[str, dict[str, dict[int, np.ndarray]]] = {}
    model_fold_metrics: dict[str, dict[str, dict[int, dict[str, float]]]] = {}
    campaign_expected = {"anomaly": (300, 10), "failure": (100, 20)}

    for campaign, (expected_n, expected_folds) in campaign_expected.items():
        model_rows[campaign] = {}
        model_results[campaign] = {}
        model_fold_cms[campaign] = {}
        model_fold_metrics[campaign] = {}
        for model_key, spec in MODELS.items():
            run_id = spec["runs"][campaign]
            run_root = spec.get("roots", {}).get(campaign, spec["root"])
            run_dir = repo / run_root / run_id
            campaign_dir = run_dir / campaign
            csv_path = campaign_dir / "all_outer_test_predictions.csv"
            result_path = campaign_dir / "results.json"
            rows = read_rows(csv_path)
            by_id = validate_predictions(rows, model_key, campaign)
            if len(rows) != expected_n:
                raise ValueError(f"{model_key}/{campaign}: expected {expected_n} predictions, got {len(rows)}")
            result = read_json(result_path)
            reported = result.get("pooled_out_of_fold_metrics")
            if not isinstance(reported, dict):
                raise ValueError(f"Missing pooled metrics in {result_path}")
            computed = metrics_from_rows(rows)
            for key in ("accuracy_top1", "accuracy_top3", "mean_reciprocal_rank", "macro_f1"):
                if not math.isclose(computed[key], float(reported[key]), rel_tol=0.0, abs_tol=1e-9):
                    raise ValueError(f"{model_key}/{campaign}: {key} does not reproduce results.json")
            fold_ids = sorted({int(row["fold"]) for row in rows})
            if fold_ids != list(range(1, expected_folds + 1)):
                raise ValueError(f"Unexpected fold IDs for {model_key}/{campaign}: {fold_ids}")
            fold_cms: dict[int, np.ndarray] = {}
            fold_metrics: dict[int, dict[str, float]] = {}
            for fold in fold_ids:
                fold_rows = [row for row in rows if int(row["fold"]) == fold]
                expected_per_fold = expected_n // expected_folds
                if len(fold_rows) != expected_per_fold:
                    raise ValueError(f"{model_key}/{campaign}/fold {fold}: expected {expected_per_fold}, got {len(fold_rows)}")
                class_counts = Counter(row["true_class"] for row in fold_rows)
                if class_counts != Counter({name: expected_per_fold // 5 for name in ROOT_CAUSES}):
                    raise ValueError(f"Unbalanced test fold {model_key}/{campaign}/{fold}: {class_counts}")
                fold_cms[fold] = confusion_matrix(fold_rows)
                fold_metrics[fold] = metrics_from_rows(fold_rows)
            model_rows[campaign][model_key] = by_id
            model_results[campaign][model_key] = computed
            model_fold_cms[campaign][model_key] = fold_cms
            model_fold_metrics[campaign][model_key] = fold_metrics

        # Enforce exact test-case, label and fold alignment across all models.
        reference_key = "masked_gnn"
        reference = model_rows[campaign][reference_key]
        for model_key in MODELS:
            candidate = model_rows[campaign][model_key]
            if set(candidate) != set(reference):
                raise ValueError(f"Test case IDs differ for {campaign}/{model_key}")
            for case_id, ref_row in reference.items():
                row = candidate[case_id]
                for field in ("true_class", "true_index", "fold"):
                    if row[field] != ref_row[field]:
                        raise ValueError(f"Case alignment mismatch: {campaign}/{case_id}/{field}")

    # Paired fold-cluster bootstrap CIs and exploratory fold-level tests.
    pair_rows: list[dict[str, Any]] = []
    fold_rows_out: list[dict[str, Any]] = []
    pending_tests: list[dict[str, Any]] = []
    bootstrap_count = max(1000, args.bootstrap)

    for campaign, (_, n_folds) in campaign_expected.items():
        folds = list(range(1, n_folds + 1))
        n_per_fold = campaign_expected[campaign][0] // n_folds
        for fold in folds:
            for model_key, spec in MODELS.items():
                m = model_fold_metrics[campaign][model_key][fold]
                fold_rows_out.append({
                    "campaign": campaign,
                    "fold": fold,
                    "model": model_key,
                    "n_test": n_per_fold,
                    "accuracy_top1": m["accuracy_top1"],
                    "macro_f1": m["macro_f1"],
                })
        cm_arrays = {
            model_key: np.stack([model_fold_cms[campaign][model_key][fold] for fold in folds])
            for model_key in MODELS
        }
        sampled_folds = rng.integers(0, n_folds, size=(bootstrap_count, n_folds))
        boot_metrics: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for model_key in MODELS:
            combined = cm_arrays[model_key][sampled_folds].sum(axis=1)
            boot_metrics[model_key] = metrics_from_confusions(combined)

        for model_a, model_b in PAIRS:
            pooled_a = model_results[campaign][model_a]
            pooled_b = model_results[campaign][model_b]
            per_fold_acc_a = np.array([model_fold_metrics[campaign][model_a][f]["accuracy_top1"] for f in folds])
            per_fold_acc_b = np.array([model_fold_metrics[campaign][model_b][f]["accuracy_top1"] for f in folds])
            per_fold_f1_a = np.array([model_fold_metrics[campaign][model_a][f]["macro_f1"] for f in folds])
            per_fold_f1_b = np.array([model_fold_metrics[campaign][model_b][f]["macro_f1"] for f in folds])
            cm_a = cm_arrays[model_a]
            cm_b = cm_arrays[model_b]
            # Paired cluster-bootstrap differences in pooled OOF performance.
            acc_ci_samples = boot_metrics[model_a][0] - boot_metrics[model_b][0]
            f1_ci_samples = boot_metrics[model_a][1] - boot_metrics[model_b][1]
            # Paired fold sign-flip tests on fold-level metrics.
            for metric, diff, pooled_diff, ci_samples in (
                ("accuracy_top1", per_fold_acc_a - per_fold_acc_b,
                 pooled_a["accuracy_top1"] - pooled_b["accuracy_top1"], acc_ci_samples),
                ("macro_f1", per_fold_f1_a - per_fold_f1_b,
                 pooled_a["macro_f1"] - pooled_b["macro_f1"], f1_ci_samples),
            ):
                ci_low, ci_high = np.quantile(ci_samples, [0.025, 0.975])
                p, test_name = sign_flip_pvalue(diff, rng)
                test = {
                    "campaign": campaign,
                    "model_a": model_a,
                    "model_b": model_b,
                    "metric": metric,
                    "p_raw": p,
                    "test": test_name,
                }
                pending_tests.append(test)
                pair_rows.append({
                    "campaign": campaign,
                    "model_a": model_a,
                    "model_b": model_b,
                    "metric": metric,
                    "pooled_oof_delta_a_minus_b": float(pooled_diff),
                    "paired_fold_mean_delta": float(diff.mean()),
                    "cluster_bootstrap_ci95_low": float(ci_low),
                    "cluster_bootstrap_ci95_high": float(ci_high),
                    "folds_a_won": int(np.sum(diff > 1e-12)),
                    "folds_tied": int(np.sum(np.abs(diff) <= 1e-12)),
                    "folds_b_won": int(np.sum(diff < -1e-12)),
                    "p_exploratory_fold_sign_flip": p,
                    "test": test_name,
                })

    adjusted = holm_adjust([item["p_raw"] for item in pending_tests])
    adjusted_map = {
        (item["campaign"], item["model_a"], item["model_b"], item["metric"]): adjusted[i]
        for i, item in enumerate(pending_tests)
    }
    for row in pair_rows:
        key = (row["campaign"], row["model_a"], row["model_b"], row["metric"])
        row["p_holm_all_12_tests"] = adjusted_map[key]

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = repo / "ai/data/experiments/paired_model_comparison_2026" / stamp
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out_dir}")
    out_dir.mkdir(parents=True)

    summary = {
        "status": "PAIRED_COMPARISON_COMPLETED",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "common_training_configuration": shared_config,
        "models": {key: {"label": spec["label"], "run_id_by_campaign": spec["runs"]} for key, spec in MODELS.items()},
        "campaign_metrics": model_results,
        "pairwise_comparisons": pair_rows,
        "inference_notes": {
            "confidence_intervals": f"Paired cluster bootstrap resampling outer folds ({bootstrap_count} draws); all cases from a selected fold stay together.",
            "hypothesis_tests": "Exploratory two-sided sign-flip tests on paired outer-fold metric differences; Holm correction across all 12 campaign/pair/metric tests.",
            "important_limitation": "Outer-fold training sets overlap, so fold-level p-values and cluster-bootstrap intervals are approximate stability summaries, not definitive independent-sample inference. Confirmatory uncertainty requires repeated independent grouped evaluations or an external test set.",
            "effect_direction": "Positive delta means model_a performs better than model_b.",
        },
        "case_alignment": {
            campaign: {
                "cases": campaign_expected[campaign][0],
                "outer_folds": campaign_expected[campaign][1],
                "same_case_ids_and_true_labels_across_models": True,
                "all_cases_evaluated_once_per_model": True,
            }
            for campaign in campaign_expected
        },
    }
    (out_dir / "paired_comparison_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    with (out_dir / "pairwise_comparisons.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = list(pair_rows[0].keys())
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(pair_rows)
    with (out_dir / "fold_level_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = list(fold_rows_out[0].keys())
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(fold_rows_out)

    lines = [
        "# Paired 2026 model comparison",
        "",
        f"Output: `{out_dir}`",
        f"Common training controls: `{json.dumps(shared_config, sort_keys=True)}`",
        "",
        "## Pooled out-of-fold metrics",
        "",
        "| Campaign | Model | Cases | Top-1 | Macro-F1 | Top-3 | MRR |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for campaign in campaign_expected:
        for model_key, spec in MODELS.items():
            m = model_results[campaign][model_key]
            lines.append(
                f"| {campaign} | {spec['label']} | {int(m['n_cases'])} | "
                f"{m['accuracy_top1']:.4f} | {m['macro_f1']:.4f} | "
                f"{m['accuracy_top3']:.4f} | {m['mean_reciprocal_rank']:.4f} |"
            )
    lines += [
        "",
        "## Paired contrasts",
        "",
        "Positive deltas favor model A. Confidence intervals resample whole outer folds.",
        "",
        "| Campaign | Model A − Model B | Metric | Pooled Δ | Fold-bootstrap 95% CI | Fold wins/ties/losses | Raw p | Holm p |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in pair_rows:
        lines.append(
            f"| {row['campaign']} | {row['model_a']} − {row['model_b']} | {row['metric']} | "
            f"{row['pooled_oof_delta_a_minus_b']:+.4f} | "
            f"[{row['cluster_bootstrap_ci95_low']:+.4f}, {row['cluster_bootstrap_ci95_high']:+.4f}] | "
            f"{row['folds_a_won']}/{row['folds_tied']}/{row['folds_b_won']} | "
            f"{row['p_exploratory_fold_sign_flip']:.4g} | {row['p_holm_all_12_tests']:.4g} |"
        )
    lines += [
        "",
        "## Interpretation limits",
        "",
        "- The predictions are paired on identical held-out cases and outer folds.",
        "- Bootstrap intervals resample whole folds, not individual cases.",
        "- Sign-flip p-values are exploratory: outer training sets overlap, so folds are not fully independent.",
        "- The anomaly campaign includes all 300 cases, including 50 author-reported silent cases whose individual identities were not supplied.",
        "- The failure and anomaly campaigns are analyzed separately.",
        "",
    ]
    (out_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"PAIRED COMPARISON PASSED: {out_dir}")
    print("Common config:", json.dumps(shared_config, sort_keys=True))
    print("\nPooled metrics:")
    for campaign in campaign_expected:
        for model_key, spec in MODELS.items():
            m = model_results[campaign][model_key]
            print(
                f"  {campaign:7} {model_key:18} "
                f"top1={m['accuracy_top1']:.4f} macroF1={m['macro_f1']:.4f} "
                f"top3={m['accuracy_top3']:.4f} MRR={m['mean_reciprocal_rank']:.4f}"
            )
    print("\nPairwise contrasts (positive favors model A):")
    for row in pair_rows:
        print(
            f"  {row['campaign']:7} {row['model_a']} - {row['model_b']} "
            f"{row['metric']}: Δ={row['pooled_oof_delta_a_minus_b']:+.4f}, "
            f"95% CI=[{row['cluster_bootstrap_ci95_low']:+.4f}, {row['cluster_bootstrap_ci95_high']:+.4f}], "
            f"Holm-p={row['p_holm_all_12_tests']:.4g}"
        )
    print("Files: REPORT.md, paired_comparison_summary.json, pairwise_comparisons.csv, fold_level_metrics.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
