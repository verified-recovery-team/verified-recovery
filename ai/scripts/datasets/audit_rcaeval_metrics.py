import argparse
import csv
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * p
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return values[lower]
    fraction = position - lower
    return values[lower] * (1 - fraction) + values[upper] * fraction


def epoch_seconds(value):
    if value is None or isinstance(value, bool):
        return None

    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.timestamp()

    if isinstance(value, date):
        value = datetime(value.year, value.month, value.day,
                         tzinfo=timezone.utc)
        return value.timestamp()

    if isinstance(value, (int, float)):
        number = float(value)
        if not math.isfinite(number):
            return None
    else:
        raw = str(value).strip().strip('"').strip("'")
        if not raw:
            return None

        try:
            number = float(raw)
        except ValueError:
            try:
                parsed = datetime.fromisoformat(
                    raw.replace("Z", "+00:00")
                )
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=timezone.utc)
                return parsed.timestamp()
            except ValueError:
                return None

        if not math.isfinite(number):
            return None

    magnitude = abs(number)
    if magnitude >= 1e17:       # nanoseconds
        number /= 1e9
    elif magnitude >= 1e14:     # microseconds
        number /= 1e6
    elif magnitude >= 1e11:     # milliseconds
        number /= 1e3

    return number


def read_injection_time(path):
    if not path.exists():
        return None, "missing_file"

    raw = path.read_text(errors="replace").strip()
    if not raw:
        return None, "empty_file"

    # First try the complete file contents.
    parsed = epoch_seconds(raw)
    if parsed is not None:
        return parsed, "parsed"

    # Also accept labeled values such as "inject_time: 1705354566".
    for line in raw.splitlines():
        parsed = epoch_seconds(line.strip())
        if parsed is not None:
            return parsed, "parsed"

        match = re.search(
            r"(?<!\d)(\d{10,}(?:\.\d+)?)(?!\d)", line
        )
        if match:
            parsed = epoch_seconds(match.group(1))
            if parsed is not None:
                return parsed, "parsed"

    return None, "unrecognized_format"


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fields, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)


def is_numeric_type(dtype):
    return (
        pa.types.is_integer(dtype)
        or pa.types.is_floating(dtype)
        or pa.types.is_decimal(dtype)
    )


def main(dataset, output):
    case_dirs = sorted(
        path for path in dataset.glob("re2ob_*") if path.is_dir()
    )
    if not case_dirs:
        raise RuntimeError(f"No re2ob_* case directories found in {dataset}")

    timestamp_rows = []
    metric_rows = []
    feature_stats = defaultdict(lambda: {
        "cases": set(),
        "rows": 0,
        "nulls": 0,
        "nans": 0,
        "infinities": 0,
        "finite": 0,
        "constant_cases": 0,
        "unique_values": set(),
    })

    processed = 0
    failed = 0

    for case_dir in case_dirs:
        case_id = case_dir.name
        parquet_path = case_dir / "metrics.parquet"
        injection_path = case_dir / "inject_time.txt"

        base = {
            "case_id": case_id,
            "status": "ok",
            "metrics_file": str(parquet_path),
        }

        if not parquet_path.exists():
            timestamp_rows.append({
                **base,
                "status": "missing_metrics_parquet",
            })
            failed += 1
            continue

        try:
            table = pq.read_table(parquet_path)
            row_count = table.num_rows
            column_names = table.column_names
            lower_names = {name.lower(): name for name in column_names}

            timestamp_col = next(
                (
                    lower_names[name]
                    for name in (
                        "time", "timestamp", "datetime",
                        "timestamp_ms", "timestamp_sec", "ts"
                    )
                    if name in lower_names
                ),
                None,
            )

            injection, injection_status = read_injection_time(
                injection_path
            )

            times = []
            timestamp_error = None

            if timestamp_col is not None:
                raw_times = table[timestamp_col].to_pylist()
                times = [epoch_seconds(value) for value in raw_times]
            else:
                timestamp_error = "timestamp_column_not_found"

            valid_times = [value for value in times if value is not None]
            rounded_times = [round(value, 6) for value in valid_times]
            frequencies = Counter(rounded_times)
            unique_times = sorted(frequencies)
            deltas = [
                unique_times[i] - unique_times[i - 1]
                for i in range(1, len(unique_times))
            ]
            positive_deltas = [delta for delta in deltas if delta > 0]

            median_interval = (
                statistics.median(positive_deltas)
                if positive_deltas else None
            )

            duplicate_rows = len(rounded_times) - len(frequencies)
            duplicate_groups = sum(
                1 for count in frequencies.values() if count > 1
            )

            original_valid = [value for value in times if value is not None]
            out_of_order = sum(
                1
                for i in range(1, len(original_valid))
                if original_valid[i] < original_valid[i - 1]
            )

            gap_count = 0
            estimated_missing_points = 0

            if median_interval and median_interval > 0:
                for delta in positive_deltas:
                    ratio = delta / median_interval
                    if ratio > 1.5:
                        gap_count += 1
                        estimated_missing_points += max(
                            0, round(ratio) - 1
                        )

            before_count = after_count = at_count = 0
            if injection is not None:
                tolerance = 1e-6
                before_count = sum(
                    value < injection - tolerance for value in valid_times
                )
                after_count = sum(
                    value > injection + tolerance for value in valid_times
                )
                at_count = sum(
                    abs(value - injection) <= tolerance
                    for value in valid_times
                )

            timestamp_rows.append({
                **base,
                "row_count": row_count,
                "timestamp_column": timestamp_col or "",
                "valid_timestamp_count": len(valid_times),
                "invalid_timestamp_count": len(times) - len(valid_times),
                "timestamp_min_epoch_s": (
                    min(valid_times) if valid_times else ""
                ),
                "timestamp_max_epoch_s": (
                    max(valid_times) if valid_times else ""
                ),
                "timestamps_monotonic": (
                    out_of_order == 0 if valid_times else ""
                ),
                "out_of_order_count": out_of_order,
                "unique_timestamp_count": len(frequencies),
                "duplicate_timestamp_rows": duplicate_rows,
                "duplicate_timestamp_groups": duplicate_groups,
                "median_interval_seconds": median_interval or "",
                "min_interval_seconds": (
                    min(positive_deltas) if positive_deltas else ""
                ),
                "p95_interval_seconds": (
                    percentile(positive_deltas, 0.95)
                    if positive_deltas else ""
                ),
                "max_interval_seconds": (
                    max(positive_deltas) if positive_deltas else ""
                ),
                "gap_count": gap_count,
                "estimated_missing_time_points": estimated_missing_points,
                "injection_time_epoch_s": injection or "",
                "injection_time_status": injection_status,
                "rows_before_injection": before_count,
                "rows_at_injection": at_count,
                "rows_after_injection": after_count,
                "timestamp_error": timestamp_error or "",
            })

            numeric_columns = [
                name for name in column_names
                if name != timestamp_col
                and is_numeric_type(table.schema.field(name).type)
            ]
            non_numeric_columns = [
                name for name in column_names
                if name != timestamp_col
                and not is_numeric_type(table.schema.field(name).type)
            ]

            # Audit each numeric metric independently.
            for name in numeric_columns:
                values = table[name].to_pylist()
                null_count = nan_count = infinity_count = 0
                finite_values = []

                for value in values:
                    if value is None:
                        null_count += 1
                        continue

                    try:
                        number = float(value)
                    except (TypeError, ValueError, OverflowError):
                        continue

                    if math.isnan(number):
                        nan_count += 1
                    elif math.isinf(number):
                        infinity_count += 1
                    else:
                        finite_values.append(number)

                unique_count = len(set(finite_values))
                is_constant = (
                    unique_count == 1 if finite_values else ""
                )
                missing_count = null_count + nan_count

                metric_rows.append({
                    "case_id": case_id,
                    "metric": name,
                    "data_type": str(table.schema.field(name).type),
                    "rows": row_count,
                    "null_count": null_count,
                    "nan_count": nan_count,
                    "infinity_count": infinity_count,
                    "missing_count": missing_count,
                    "missing_percent": (
                        100 * missing_count / row_count if row_count else ""
                    ),
                    "finite_value_count": len(finite_values),
                    "unique_finite_values": unique_count,
                    "is_constant": is_constant,
                    "minimum": (
                        min(finite_values) if finite_values else ""
                    ),
                    "maximum": (
                        max(finite_values) if finite_values else ""
                    ),
                })

                stats = feature_stats[name]
                stats["cases"].add(case_id)
                stats["rows"] += row_count
                stats["nulls"] += null_count
                stats["nans"] += nan_count
                stats["infinities"] += infinity_count
                stats["finite"] += len(finite_values)
                stats["unique_values"].update(finite_values)
                if is_constant is True:
                    stats["constant_cases"] += 1

            # Record schema details in the case report.
            timestamp_rows[-1]["numeric_metric_column_count"] = len(
                numeric_columns
            )
            timestamp_rows[-1]["non_numeric_columns"] = ";".join(
                non_numeric_columns
            )

            processed += 1

        except Exception as exc:
            timestamp_rows.append({
                **base,
                "status": "audit_error",
                "error": f"{type(exc).__name__}: {exc}",
            })
            failed += 1

    total_cases = len(case_dirs)
    feature_rows = []

    for name, stats in sorted(feature_stats.items()):
        present = len(stats["cases"])
        feature_rows.append({
            "metric": name,
            "cases_present": present,
            "cases_absent": total_cases - present,
            "case_coverage_percent": 100 * present / total_cases,
            "total_rows_when_present": stats["rows"],
            "null_count": stats["nulls"],
            "nan_count": stats["nans"],
            "infinity_count": stats["infinities"],
            "missing_count": stats["nulls"] + stats["nans"],
            "missing_percent": (
                100 * (stats["nulls"] + stats["nans"]) / stats["rows"]
                if stats["rows"] else ""
            ),
            "finite_value_count": stats["finite"],
            "constant_case_count": stats["constant_cases"],
            "global_unique_finite_values": len(stats["unique_values"]),
        })

    write_csv(
        output / "case_timestamp_audit.csv",
        timestamp_rows,
        [
            "case_id", "status", "metrics_file", "row_count",
            "timestamp_column", "valid_timestamp_count",
            "invalid_timestamp_count", "timestamp_min_epoch_s",
            "timestamp_max_epoch_s", "timestamps_monotonic",
            "out_of_order_count", "unique_timestamp_count",
            "duplicate_timestamp_rows", "duplicate_timestamp_groups",
            "median_interval_seconds", "min_interval_seconds",
            "p95_interval_seconds", "max_interval_seconds",
            "gap_count", "estimated_missing_time_points",
            "injection_time_epoch_s", "injection_time_status",
            "rows_before_injection", "rows_at_injection",
            "rows_after_injection", "numeric_metric_column_count",
            "non_numeric_columns", "timestamp_error", "error",
        ],
    )

    write_csv(
        output / "metric_column_audit.csv",
        metric_rows,
        [
            "case_id", "metric", "data_type", "rows", "null_count",
            "nan_count", "infinity_count", "missing_count",
            "missing_percent", "finite_value_count",
            "unique_finite_values", "is_constant", "minimum", "maximum",
        ],
    )

    write_csv(
        output / "metric_feature_coverage.csv",
        feature_rows,
        [
            "metric", "cases_present", "cases_absent",
            "case_coverage_percent", "total_rows_when_present",
            "null_count", "nan_count", "infinity_count",
            "missing_count", "missing_percent", "finite_value_count",
            "constant_case_count", "global_unique_finite_values",
        ],
    )

    summary = {
        "dataset": str(dataset),
        "output_directory": str(output),
        "case_directories_found": total_cases,
        "cases_audited": processed,
        "cases_failed": failed,
        "numeric_metric_columns_found": len(feature_rows),
        "per_case_metric_audit_rows": len(metric_rows),
        "method_notes": [
            "Original dataset files were only read, never modified.",
            "Numeric metrics are audited separately from timestamp columns.",
            "Missing metric values count nulls and NaNs; infinities are reported separately.",
            "A constant metric has exactly one distinct finite value within that case.",
            "Missing time points are estimates based on the median positive interval between unique timestamps.",
            "Rows before/after injection count only rows with valid timestamps.",
            "Numeric epoch timestamps are automatically interpreted as seconds, milliseconds, microseconds, or nanoseconds by magnitude.",
        ],
    }

    (output / "audit_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\n========== RCAEval METRIC AUDIT ==========")
    print(f"Case directories found:       {total_cases}")
    print(f"Cases audited successfully:   {processed}")
    print(f"Cases with errors:             {failed}")
    print(f"Distinct numeric metrics:      {len(feature_rows)}")
    print(f"Per-case metric audit rows:    {len(metric_rows)}")
    print("\nReports:")
    print(f"  {output / 'case_timestamp_audit.csv'}")
    print(f"  {output / 'metric_column_audit.csv'}")
    print(f"  {output / 'metric_feature_coverage.csv'}")
    print(f"  {output / 'audit_summary.json'}")

    if failed:
        print("\nWARNING: Some cases could not be audited. Check case_timestamp_audit.csv.")

    print("\nAudit finished.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    main(args.dataset, args.out)
