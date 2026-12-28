import json, traceback, sys
from pathlib import Path
from collections import Counter
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

REPO = "phamquiluan/RCAEval"
DEST = Path(sys.argv[1])
REPORT = DEST / "inspection-report.txt"

def log(*args):
    message = " ".join(str(x) for x in args)
    print(message, flush=True)
    with REPORT.open("a", encoding="utf-8") as f:
        f.write(message + "\n")
        f.flush()

def main():
    REPORT.write_text("", encoding="utf-8")

    log("RCAEval RE2-OB acquisition and inspection")
    log("Repository:", REPO)

    info = HfApi().dataset_info(REPO)
    revision = info.sha or "main"
    log("Pinned revision:", revision)

    log("\n1. Downloading documentation and case index")

    index_path = hf_hub_download(
        repo_id=REPO,
        repo_type="dataset",
        filename="cases.parquet",
        revision=revision,
        local_dir=str(DEST)
    )

    readme_path = hf_hub_download(
        repo_id=REPO,
        repo_type="dataset",
        filename="README.md",
        revision=revision,
        local_dir=str(DEST)
    )

    index = pq.read_table(index_path).to_pylist()

    cases = [
        r for r in index
        if str(r.get("dataset", "")).upper() == "RE2-OB"
    ]

    log("Total indexed cases:", len(index))
    log("RE2-OB cases:", len(cases))

    if len(cases) != 90:
        raise RuntimeError(
            f"Expected 90 RE2-OB cases; found {len(cases)}"
        )

    case_names = []
    for r in cases:
        name = r.get("case")
        if not isinstance(name, str) or not name.startswith("re2ob_"):
            raise RuntimeError(f"Unexpected case directory name: {name!r}")
        case_names.append(name)

    log("\n2. Downloading only the 90 RE2-OB case directories")

    patterns = [f"{name}/*" for name in case_names]

    snapshot_download(
        repo_id=REPO,
        repo_type="dataset",
        revision=revision,
        allow_patterns=patterns,
        local_dir=str(DEST),
        max_workers=4
    )

    log("Download operation finished.")

    log("\n3. Ground-truth label distributions")
    log("Root-cause services:",
        dict(Counter(r["root_cause_service"] for r in cases)))
    log("Fault types:",
        dict(Counter(r["fault"] for r in cases)))

    log("\n4. Inspecting case telemetry")

    all_metrics = set()
    file_counts = Counter()
    schema_counts = {
        "metrics": Counter(),
        "logs": Counter(),
        "traces": Counter()
    }

    case_results = []
    problems = []

    for i, r in enumerate(cases, 1):
        name = r["case"]
        folder = DEST / name

        result = {
            "case": name,
            "root_cause_service": r.get("root_cause_service"),
            "fault": r.get("fault"),
            "repetition": r.get("repetition"),
            "inject_time": r.get("inject_time")
        }

        if not folder.is_dir():
            problems.append(f"{name}: directory missing")
            continue

        inject_file = folder / "inject_time.txt"
        if not inject_file.exists():
            problems.append(f"{name}: inject_time.txt missing")
        else:
            actual_injection = int(inject_file.read_text().strip())
            result["inject_time_file"] = actual_injection
            if actual_injection != int(r["inject_time"]):
                problems.append(f"{name}: injection timestamp mismatch")

        for kind in ("metrics", "logs", "traces"):
            path = folder / f"{kind}.parquet"

            if not path.exists():
                result[f"{kind}_rows"] = 0
                if r.get(f"has_{kind}", False):
                    problems.append(f"{name}: {kind}.parquet missing")
                continue

            pf = pq.ParquetFile(path)
            schema = pf.schema_arrow
            names = schema.names
            count = pf.metadata.num_rows

            file_counts[kind] += count
            schema_counts[kind][tuple(names)] += 1
            result[f"{kind}_rows"] = count

            if kind == "metrics":
                time_col = next(
                    (c for c in names if c.lower() == "time"), None
                )
                metric_cols = [c for c in names if c != time_col]
                all_metrics.update(metric_cols)

                result["metric_columns"] = len(metric_cols)
                result["metric_column_names"] = metric_cols

                if not time_col:
                    problems.append(f"{name}: no time column")
                else:
                    values = pf.read(columns=[time_col]).column(0).to_pylist()
                    values = [int(v) for v in values if v is not None]

                    if values:
                        injection = int(r["inject_time"])
                        result["normal_rows"] = sum(v < injection for v in values)
                        result["faulty_rows"] = sum(v >= injection for v in values)
                        result["metric_time_start"] = min(values)
                        result["metric_time_end"] = max(values)
                    else:
                        problems.append(f"{name}: no metric timestamps")

        case_results.append(result)

        if i % 10 == 0:
            log(f"Inspected {i}/90 cases")

    log("\n5. Aggregate telemetry results")
    log("Cases inspected:", len(case_results))
    log("Total metric columns across cases:", len(all_metrics))
    log("Metric column names:", sorted(all_metrics))
    log("Telemetry row totals:", dict(file_counts))

    for kind, schemas in schema_counts.items():
        log(f"\n{kind} schema variants:")
        for cols, count in schemas.items():
            log(f"  {count} cases; {len(cols)} columns: {cols}")

    log("\n6. Case-level sample")
    for r in case_results[:5]:
        log(json.dumps(r, default=str))

    log("\n7. Validation")
    log("Expected cases:", 90)
    log("Successfully inspected:", len(case_results))
    log("Detected problems:", len(problems))

    for problem in problems[:100]:
        log("WARNING:", problem)

    summary = {
        "repository": REPO,
        "revision": revision,
        "dataset": "RE2-OB",
        "expected_cases": 90,
        "inspected_cases": len(case_results),
        "root_cause_distribution": dict(
            Counter(r["root_cause_service"] for r in cases)
        ),
        "fault_distribution": dict(
            Counter(r["fault"] for r in cases)
        ),
        "telemetry_rows": dict(file_counts),
        "metric_columns": sorted(all_metrics),
        "problems": problems,
        "cases": case_results
    }

    (DEST / "inspection.json").write_text(
        json.dumps(summary, indent=2, default=str)
    )

    log("\nInspection JSON:", DEST / "inspection.json")
    log("Dataset README:", readme_path)
    log("Full report:", REPORT)

    if len(case_results) == 90 and not problems:
        log("\nACQUISITION AND INSPECTION PASSED")
    else:
        log("\nACQUISITION FINISHED WITH WARNINGS")

try:
    main()
except Exception:
    log("\nERROR: Inspection failed")
    log(traceback.format_exc())
    sys.exit(1)
