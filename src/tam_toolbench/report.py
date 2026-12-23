"""JSON and CSV reporting module for TAM-ToolBench."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def build_report_from_eval_logs(
    eval_logs: list[Any],
    model_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract language-wise metrics and failure taxonomy from one or more Inspect EvalLogs."""
    per_sample_map: dict[str, dict[str, Any]] = {}
    first_log = eval_logs[0] if eval_logs else None
    statuses = [str(getattr(lg, "status", "unknown")) for lg in eval_logs]

    for eval_log in eval_logs:
        samples = getattr(eval_log, "samples", None) or []
        for sample in samples:
            if not getattr(sample, "scores", None):
                continue
            meta = sample.metadata or {}
            language = meta.get("language", "unknown")
            scenario_id = meta.get("scenario_id", str(sample.id))
            task_id = meta.get("task_id", "")

            score_obj = next(iter((sample.scores or {}).values()), None)
            score_meta = (score_obj.metadata if score_obj else None) or {}

            failures = list(score_meta.get("failures", []))
            if getattr(sample, "error", None):
                failures.append("INFRASTRUCTURE_ERROR")
                failures = sorted(set(failures))

            row = {
                "scenario_id": scenario_id,
                "task_id": task_id,
                "language": language,
                "tool_selection_ok": bool(score_meta.get("tool_selection_ok", False)),
                "argument_ok": bool(score_meta.get("argument_ok", False)),
                "tool_exec_ok": bool(score_meta.get("tool_exec_ok", False)),
                "end_to_end_ok": bool(score_meta.get("end_to_end_ok", False)),
                "observed_tools": score_meta.get("observed_tools", []),
                "failures": failures,
                "total_time_s": round(float(getattr(sample, "total_time", 0.0) or 0.0), 2),
            }
            per_sample_map[scenario_id] = row

    per_sample_rows = [per_sample_map[k] for k in sorted(per_sample_map.keys())]
    lang_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    failure_counts: Counter[str] = Counter()
    for row in per_sample_rows:
        lang_buckets[row["language"]].append(row)
        for f_cat in row["failures"]:
            failure_counts[f_cat] += 1

    language_summary: dict[str, dict[str, Any]] = {}
    for lang, rows in sorted(lang_buckets.items()):
        n = len(rows)
        language_summary[lang] = {
            "samples": n,
            "tool_selection_accuracy": round(sum(r["tool_selection_ok"] for r in rows) / n, 4),
            "argument_accuracy": round(sum(r["argument_ok"] for r in rows) / n, 4),
            "tool_execution_success": round(sum(r["tool_exec_ok"] for r in rows) / n, 4),
            "end_to_end_success": round(sum(r["end_to_end_ok"] for r in rows) / n, 4),
            "avg_latency_s": round(sum(r["total_time_s"] for r in rows) / n, 2),
        }

    total_n = len(per_sample_rows)
    overall = (
        {
            "samples": total_n,
            "tool_selection_accuracy": round(sum(r["tool_selection_ok"] for r in per_sample_rows) / total_n, 4),
            "argument_accuracy": round(sum(r["argument_ok"] for r in per_sample_rows) / total_n, 4),
            "tool_execution_success": round(sum(r["tool_exec_ok"] for r in per_sample_rows) / total_n, 4),
            "end_to_end_success": round(sum(r["end_to_end_ok"] for r in per_sample_rows) / total_n, 4),
            "avg_latency_s": round(sum(r["total_time_s"] for r in per_sample_rows) / total_n, 2),
        }
        if total_n
        else {"samples": 0}
    )

    return {
        "model": str(getattr(first_log.eval, "model", "unknown")) if first_log else "unknown",
        "status": "success" if statuses and all(s == "success" for s in statuses) else ",".join(statuses),
        "model_config": model_config or {},
        "overall": overall,
        "by_language": language_summary,
        "failure_counts": dict(sorted(failure_counts.items())),
        "samples": per_sample_rows,
    }


def build_report_from_eval_log(
    eval_log: Any,
    model_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compatibility wrapper for single-log callers."""
    return build_report_from_eval_logs([eval_log], model_config=model_config)


def export_reports(
    eval_log: Any,
    report_dir: Path,
    model_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write JSON summary report and CSV per-sample report to report_dir."""
    logs = eval_log if isinstance(eval_log, list) else [eval_log]
    report_dir.mkdir(parents=True, exist_ok=True)
    report = build_report_from_eval_logs(logs, model_config=model_config)

    json_path = report_dir / "phase0_report.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    csv_path = report_dir / "phase0_samples.csv"
    fieldnames = [
        "scenario_id",
        "task_id",
        "language",
        "tool_selection_ok",
        "argument_ok",
        "tool_exec_ok",
        "end_to_end_ok",
        "observed_tools",
        "failures",
        "total_time_s",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in report["samples"]:
            writer.writerow(
                {
                    **row,
                    "observed_tools": ";".join(row["observed_tools"]),
                    "failures": ";".join(row["failures"]),
                }
            )

    return report
