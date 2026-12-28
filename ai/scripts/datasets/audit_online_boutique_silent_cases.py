#!/usr/bin/env python3
import csv
import io
import json
import math
import re
import statistics
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

SOURCE = Path("ai/data/external_compatibility_audit/online-boutique-2026-zenodo-22942816")
ARCHIVE = SOURCE / "ob_online_boutique.zip"
MANIFEST = Path("ai/data/processed/online_boutique_2026/20261225T230336Z/anomaly_case_manifest.csv")

NAME_RE = re.compile(r"_(\d{8})-(\d{6})_(\d{8})-(\d{6})\.(?:json|csv)$")

FAULT_FEATURES = {
    "cpu": ("cpu", "latency_50", "latency_90", "error", "workload"),
    "mem": ("mem", "latency_50", "latency_90", "error", "workload"),
    "disk": ("diskio", "latency_50", "latency_90", "error", "workload"),
    "delay": ("latency_50", "latency_90", "error", "workload"),
    "loss": ("error", "latency_50", "latency_90", "workload"),
    "socket": ("socket", "latency_50", "latency_90", "error", "workload"),
}

def unix_time(date, clock):
    return datetime.strptime(date + clock, "%Y%m%d%H%M%S").replace(
        tzinfo=timezone.utc
    ).timestamp()

def file_interval(name):
    match = NAME_RE.search(name)
    if not match:
        return None
    a, b, c, d = match.groups()
    return unix_time(a, b), unix_time(c, d)

def overlapping(index, start, end):
    return [
        name for a, b, name in index
        if a < end and b >= start
    ]

def percentile(values, fraction):
    values = sorted(values)
    if not values:
        return None
    pos = (len(values) - 1) * fraction
    low = int(pos)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (pos - low)

def describe(values):
    if not values:
        return {"n": 0, "median": None, "mean": None, "p95": None,
                "min": None, "max": None}
    return {
        "n": len(values),
        "median": statistics.median(values),
        "mean": statistics.fmean(values),
        "p95": percentile(values, 0.95),
        "min": min(values),
        "max": max(values),
    }

def injection_fields(raw):
    result = {}
    for line in raw.decode("utf-8", errors="replace").splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            result[key.strip()] = value.strip()
    return result

def main():
    assert ARCHIVE.is_file(), ARCHIVE
    assert MANIFEST.is_file(), MANIFEST

    with MANIFEST.open(newline="", encoding="utf-8") as f:
        cases = list(csv.DictReader(f))

    assert len(cases) == 300, f"Expected 300 cases, found {len(cases)}"

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = Path("ai/data/processed/online_boutique_2026/silent_case_audit") / stamp
    output.mkdir(parents=True, exist_ok=False)

    case_rows = []
    feature_rows = []
    event_rows = []
    summary_counts = Counter()

    with zipfile.ZipFile(ARCHIVE) as z:
        names = [
            item.filename for item in z.infolist()
            if not item.is_dir()
        ]

        metric_index = []
        event_index = []

        for name in names:
            if name.startswith("ob_online_boutique/data/metrics/") and name.endswith(".json"):
                span = file_interval(name)
                if span:
                    metric_index.append((*span, name))

            elif name.startswith("ob_online_boutique/data/events/") and name.endswith(".csv"):
                span = file_interval(name)
                if span:
                    event_index.append((*span, name))

        metric_index.sort()
        event_index.sort()

        print("Metric files indexed:", len(metric_index))
        print("Event files indexed:", len(event_index))

        @lru_cache(maxsize=8)
        def load_metric(name):
            return json.loads(z.read(name))

        @lru_cache(maxsize=24)
        def load_event_csv(name):
            content = z.read(name).decode("utf-8", errors="replace")
            return list(csv.DictReader(io.StringIO(content)))

        def metric_phase(service, start, end):
            collected = defaultdict(dict)

            for name in overlapping(metric_index, start, end):
                data = load_metric(name)

                for key, points in data.items():
                    target = key.startswith(service + "_")
                    frontend = key in {
                        "frontend_latency_50",
                        "frontend_latency_90",
                        "frontend_error",
                        "frontend_workload",
                    }
                    if not target and not frontend:
                        continue

                    for timestamp, value in points:
                        timestamp = float(timestamp)
                        if not start <= timestamp < end or value is None:
                            continue
                        value = float(value)
                        if math.isfinite(value):
                            collected[key][timestamp] = value

            return {
                key: list(values.values())
                for key, values in collected.items()
            }

        def event_evidence(service, fault, start, end):
            expected = f"chaos-{fault}-{service}"
            reasons = Counter()
            matched = 0

            for name in overlapping(event_index, start - 5, end + 5):
                for row in load_event_csv(name):
                    if expected not in row.get("object_name", ""):
                        continue
                    try:
                        timestamp = float(row.get("timestamp", "nan"))
                    except ValueError:
                        continue

                    if start - 5 <= timestamp <= end + 5:
                        matched += 1
                        reasons[row.get("reason", "unknown")] += 1
                        event_rows.append({
                            "service": service,
                            "fault_type": fault,
                            "event_time": timestamp,
                            "event_type": row.get("type", ""),
                            "reason": row.get("reason", ""),
                            "object_name": row.get("object_name", ""),
                            "message": row.get("message", ""),
                        })

            return matched, reasons

        for position, case in enumerate(cases, start=1):
            service = case["root_cause"]
            fault = case["fault_type"]
            case_file = case["case_file"]
            start = int(case["injection_start_epoch_s"])
            end = int(case["injection_end_epoch_s"])
            duration = end - start

            injection_path = "ob_online_boutique/injections/" + case_file
            injected = injection_fields(z.read(injection_path))

            assert injected["Service"] == service
            assert injected["Type"] == fault
            assert int(injected["ID"]) == int(case["injection_id"])
            assert int(injected["Start_Unix"]) == start
            assert int(injected["End_Unix"]) == end

            baseline = metric_phase(service, start - 300, start)
            active = metric_phase(service, start, end + 1)
            recovery = metric_phase(service, end + 1, end + 301)

            target_features = FAULT_FEATURES[fault]
            target_shift_count = 0
            target_coverage_count = 0
            frontend_shift_count = 0
            frontend_coverage_count = 0
            target_feature_deltas = []

            all_keys = sorted(set(baseline) | set(active) | set(recovery))

            for key in all_keys:
                b = describe(baseline.get(key, []))
                a = describe(active.get(key, []))
                r = describe(recovery.get(key, []))

                base_name = key[len("frontend_"):] if key.startswith("frontend_") else key[len(service) + 1:]
                is_frontend = key.startswith("frontend_")
                relevant = (
                    base_name in target_features
                    if not is_frontend else base_name in {
                        "latency_50", "latency_90", "error", "workload"
                    }
                )

                delta_pct = None
                robust_z = None
                shift = False

                if b["median"] is not None and a["median"] is not None:
                    delta = a["median"] - b["median"]
                    if abs(b["median"]) > 1e-12:
                        delta_pct = 100.0 * delta / abs(b["median"])

                    base_values = baseline[key]
                    mad = statistics.median(
                        abs(v - b["median"]) for v in base_values
                    )
                    robust_scale = 1.4826 * mad

                    if robust_scale > 1e-12:
                        robust_z = delta / robust_scale

                    shift = (
                        (delta_pct is not None and abs(delta_pct) >= 20.0)
                        or (robust_z is not None and abs(robust_z) >= 3.0)
                        or (
                            base_name == "error"
                            and b["p95"] == 0
                            and a["p95"] is not None
                            and a["p95"] > 0
                        )
                    )

                    if relevant and not is_frontend:
                        target_coverage_count += 1
                        target_shift_count += int(shift)
                        target_feature_deltas.append(
                            f"{base_name}:{delta_pct:.1f}%"
                            if delta_pct is not None else f"{base_name}:absolute-change"
                        )

                    if relevant and is_frontend:
                        frontend_coverage_count += 1
                        frontend_shift_count += int(shift)

                feature_rows.append({
                    "case_id": case["case_id"],
                    "service": service,
                    "fault_type": fault,
                    "metric": key,
                    "baseline_n": b["n"],
                    "baseline_median": b["median"],
                    "baseline_p95": b["p95"],
                    "injection_n": a["n"],
                    "injection_median": a["median"],
                    "injection_p95": a["p95"],
                    "recovery_n": r["n"],
                    "recovery_median": r["median"],
                    "recovery_p95": r["p95"],
                    "change_percent": delta_pct,
                    "robust_z": robust_z,
                    "screen_shift_20pct_or_3mad": shift,
                })

            event_count, reasons = event_evidence(service, fault, start, end)
            started = reasons.get("Started", 0)
            recovered = reasons.get("Recovered", 0)

            enough_target = target_coverage_count == len(target_features)
            enough_frontend = frontend_coverage_count == 4

            if target_shift_count or frontend_shift_count:
                screen = "possible_observable_metric_shift"
            elif enough_target and enough_frontend:
                screen = "no_large_shift_detected_by_screen"
            else:
                screen = "inconclusive_metric_coverage"

            row = {
                "case_id": case["case_id"],
                "case_file": case_file,
                "service": service,
                "fault_type": fault,
                "injection_id": case["injection_id"],
                "start_utc": injected["Start_UTC"],
                "end_utc": injected["End_UTC"],
                "duration_seconds": duration,
                "baseline_window_seconds": 300,
                "target_relevant_features_covered": target_coverage_count,
                "target_relevant_features_expected": len(target_features),
                "target_metric_shifts": target_shift_count,
                "frontend_features_covered": frontend_coverage_count,
                "frontend_metric_shifts": frontend_shift_count,
                "chaos_event_rows": event_count,
                "chaos_started_events": started,
                "chaos_recovered_events": recovered,
                "metric_screen": screen,
                "target_metric_deltas": ";".join(target_feature_deltas),
                "author_signal_status": case.get("signal_status", ""),
            }
            case_rows.append(row)
            summary_counts[(service, fault, screen)] += 1

            if position % 25 == 0:
                print(f"Processed {position}/{len(cases)} injections")

    def write_csv(path, rows):
        if not rows:
            return
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(output / "case_screening.csv", case_rows)
    write_csv(output / "metric_features.csv", feature_rows)
    write_csv(output / "chaos_event_evidence.csv", event_rows)

    report = [
        "# Online Boutique 2026 silent-injection investigation",
        "",
        f"Generated UTC: {stamp}",
        f"Cases audited: {len(case_rows)}",
        f"Metric feature rows: {len(feature_rows)}",
        f"Matching Kubernetes event rows: {len(event_rows)}",
        "",
        "## Screening counts",
        "",
        "| Service | Fault | Screen result | Cases |",
        "|---|---|---|---:|",
    ]

    for (service, fault, screen), count in sorted(summary_counts.items()):
        report.append(f"| {service} | {fault} | {screen} | {count} |")

    report += [
        "",
        "## Method and limitations",
        "",
        "- Baseline: 300 seconds immediately before injection.",
        "- Active: full injection interval.",
        "- Recovery: 300 seconds immediately after injection.",
        "- Target-service metrics and selected frontend metrics are compared.",
        "- A shift is flagged if the median changes by at least 20%, or by at least",
        "  three baseline median-absolute-deviations. A new nonzero error p95 is also flagged.",
        "- Kubernetes chaos events are checked by service and fault object name.",
        "- These thresholds are exploratory screening rules, not author-provided definitions",
        "  of silence or statistical proof of causation.",
        "- A case with no large metric shift is only a candidate; logs and traces must",
        "  be examined before concluding that the injection had no observable impact.",
        "- No cases are excluded or automatically labelled as author-confirmed silent.",
        "",
        "## Files",
        "",
        "- case_screening.csv: one row per injection.",
        "- metric_features.csv: phase-level measurements and baseline comparisons.",
        "- chaos_event_evidence.csv: matching Kubernetes injection events.",
    ]

    (output / "REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    print("\nAUDIT COMPLETED")
    print("Cases:", len(case_rows))
    print("Metric feature rows:", len(feature_rows))
    print("Event rows:", len(event_rows))
    print("Output:", output)
    print("Report:", output / "REPORT.md")

if __name__ == "__main__":
    main()
