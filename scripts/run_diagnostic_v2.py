"""Clean V2 diagnostic experiment: max_tokens=2048 vs 4096 with strengthened scorer."""

from __future__ import annotations

import csv
import glob
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from inspect_ai import Task, eval as inspect_eval
from inspect_ai.log import read_eval_log
from inspect_ai.model import ChatMessageAssistant, GenerateConfig, get_model
from inspect_ai.solver import generate, system_message, use_tools

from tam_toolbench.dataset import load_benchmark_dataset, to_inspect_samples
from tam_toolbench.db import init_sales_db, verify_sales_db_row_count
from tam_toolbench.runner import SYSTEM_PROMPT, isolate_sample_output
from tam_toolbench.scorer import _verify_csv, tam_toolbench_scorer
from tam_toolbench.tools import calculator, export_csv, query_sales

DIAG_TASK_IDS = ("T01", "T02", "T05", "T06", "T07")


def _extract_output_tokens(sample: Any) -> int:
    usage = getattr(sample, "model_usage", None) or {}
    return sum(int(getattr(u, "output_tokens", 0) or 0) for u in usage.values())


def _has_native_tool_call(sample: Any) -> bool:
    for msg in getattr(sample, "messages", None) or []:
        if isinstance(msg, ChatMessageAssistant) and getattr(msg, "tool_calls", None):
            return True
    return False


def run_config_v2(label: str, max_tokens: int, batch_size: int = 3) -> tuple[list[Any], list[dict[str, Any]]]:
    log_dir = Path(f"logs/diag_v2_{label}")
    output_root = Path(f"outputs/diag_v2_{label}")
    db_path = init_sales_db(Path("data/sales.db"), overwrite=False)
    row_count = verify_sales_db_row_count(db_path)
    assert row_count == 20, f"Expected 20 rows, found {row_count}"

    ds = load_benchmark_dataset(Path("data/scenarios.json"))
    all_samples = [
        s
        for s in to_inspect_samples(ds)
        if s.metadata and s.metadata.get("task_id") in DIAG_TASK_IDS
    ]

    log_dir.mkdir(parents=True, exist_ok=True)
    scored_ids: set[str] = set()
    existing_logs: list[Any] = []
    infra_events: list[dict[str, Any]] = []

    for p in sorted(glob.glob(str(log_dir / "*.eval"))):
        lg = read_eval_log(p)
        existing_logs.append(lg)
        if str(getattr(lg, "status", "")) != "success":
            infra_events.append({"log_file": p, "status": str(lg.status)})
        for s in lg.samples or []:
            if getattr(s, "error", None):
                infra_events.append(
                    {
                        "log_file": p,
                        "sample_id": str(s.id),
                        "error": str(getattr(s.error, "message", s.error)),
                    }
                )
            elif s.scores:
                scored_ids.add(str(s.id))

    remaining = [s for s in all_samples if str(s.id) not in scored_ids]
    print(f"[{label}] DB rows={row_count}. Scored={len(scored_ids)}/15. Remaining={len(remaining)}.", flush=True)

    config = GenerateConfig(
        temperature=0.0,
        seed=42,
        max_tokens=max_tokens,
        max_connections=1,
        extra_body={"reasoning": {"effort": "none"}},
    )
    model = get_model("ollama/qwen3:4b", config=config, emulate_tools=False)

    for i in range(0, len(remaining), batch_size):
        batch = remaining[i : i + batch_size]
        print(f"[{label}] Running batch {i // batch_size + 1}: {[s.id for s in batch]}", flush=True)
        task = Task(
            dataset=batch,
            solver=[
                isolate_sample_output(output_root),
                system_message(SYSTEM_PROMPT),
                use_tools(query_sales(db_path), calculator(), export_csv()),
                generate(),
            ],
            scorer=tam_toolbench_scorer(output_root=output_root, max_turns=8),
            message_limit=16,
        )
        new_logs = inspect_eval(task, model=model, log_dir=str(log_dir), display="plain")
        existing_logs.extend(new_logs)
        for lg in new_logs:
            if str(getattr(lg, "status", "")) != "success":
                infra_events.append({"log_file": str(getattr(lg, "location", "")), "status": str(lg.status)})
            for s in lg.samples or []:
                if getattr(s, "error", None):
                    infra_events.append(
                        {
                            "sample_id": str(s.id),
                            "error": str(getattr(s.error, "message", s.error)),
                        }
                    )

    return existing_logs, infra_events


def summarize_config_v2(
    label: str,
    max_tokens: int,
    logs: list[Any],
    output_root: Path,
    infra_events: list[dict[str, Any]],
) -> dict[str, Any]:
    sample_map: dict[str, dict[str, Any]] = {}
    for lg in logs:
        for s in lg.samples or []:
            if getattr(s, "error", None) or not getattr(s, "scores", None):
                continue
            meta = s.metadata or {}
            score_obj = next(iter(s.scores.values()), None)
            sm = (score_obj.metadata if score_obj else None) or {}
            failures = list(sm.get("failures", []))

            expected_csv = meta.get("expected_csv")
            csv_ok: bool | None = None
            if expected_csv is not None:
                csv_failures = _verify_csv(output_root / str(s.id), expected_csv)
                csv_ok = len(csv_failures) == 0

            sample_map[str(s.id)] = {
                "config": label,
                "max_tokens": max_tokens,
                "scenario_id": str(s.id),
                "task_id": meta.get("task_id", ""),
                "language": meta.get("language", ""),
                "native_tool_call": _has_native_tool_call(s),
                "tool_selection_ok": bool(sm.get("tool_selection_ok", False)),
                "argument_ok": bool(sm.get("argument_ok", False)),
                "tool_exec_ok": bool(sm.get("tool_exec_ok", False)),
                "tool_result_ok": bool(sm.get("tool_result_ok", False)),
                "final_response_ok": bool(sm.get("final_response_ok", False)),
                "csv_ok": csv_ok,
                "end_to_end_ok": bool(sm.get("end_to_end_ok", False)),
                "output_tokens": _extract_output_tokens(s),
                "total_time_s": round(float(getattr(s, "total_time", 0.0) or 0.0), 2),
                "observed_tools": sm.get("observed_tools", []),
                "failures": failures,
            }

    rows = [sample_map[k] for k in sorted(sample_map.keys())]
    by_lang: dict[str, dict[str, Any]] = {}
    by_task: dict[str, dict[str, Any]] = {}
    lang_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    task_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    fail_counts: Counter[str] = Counter()

    for r in rows:
        lang_buckets[r["language"]].append(r)
        task_buckets[r["task_id"]].append(r)
        for fc in r["failures"]:
            fail_counts[fc] += 1

    def _agg(items: list[dict[str, Any]]) -> dict[str, Any]:
        m = len(items)
        csv_items = [x["csv_ok"] for x in items if x["csv_ok"] is not None]
        return {
            "samples": m,
            "native_tool_call_rate": round(sum(x["native_tool_call"] for x in items) / m, 4),
            "tool_selection_accuracy": round(sum(x["tool_selection_ok"] for x in items) / m, 4),
            "argument_accuracy": round(sum(x["argument_ok"] for x in items) / m, 4),
            "tool_execution_success": round(sum(x["tool_exec_ok"] for x in items) / m, 4),
            "tool_result_correctness": round(sum(x["tool_result_ok"] for x in items) / m, 4),
            "final_response_correctness": round(sum(x["final_response_ok"] for x in items) / m, 4),
            "csv_correctness": round(sum(bool(v) for v in csv_items) / len(csv_items), 4) if csv_items else None,
            "csv_samples": len(csv_items),
            "end_to_end_success": round(sum(x["end_to_end_ok"] for x in items) / m, 4),
            "avg_output_tokens": round(sum(x["output_tokens"] for x in items) / m, 1),
            "avg_latency_s": round(sum(x["total_time_s"] for x in items) / m, 2),
        }

    for lang, items in sorted(lang_buckets.items()):
        by_lang[lang] = _agg(items)
    for tid, items in sorted(task_buckets.items()):
        by_task[tid] = _agg(items)

    return {
        "config": label,
        "max_tokens": max_tokens,
        "overall": _agg(rows) if rows else {"samples": 0},
        "by_language": by_lang,
        "by_task": by_task,
        "failure_counts": dict(sorted(fail_counts.items())),
        "infrastructure_events": infra_events,
        "samples": rows,
    }


def main() -> None:
    report_dir = Path("reports/diagnostic_v2")
    report_dir.mkdir(parents=True, exist_ok=True)

    logs_a, infra_a = run_config_v2("a_2048", max_tokens=2048)
    logs_b, infra_b = run_config_v2("b_4096", max_tokens=4096)

    sum_a = summarize_config_v2("A_2048", 2048, logs_a, Path("outputs/diag_v2_a_2048"), infra_a)
    sum_b = summarize_config_v2("B_4096", 4096, logs_b, Path("outputs/diag_v2_b_4096"), infra_b)

    comparison = {
        "experiment": "diagnostic_v2_max_tokens_2048_vs_4096",
        "db_rows_verified": verify_sales_db_row_count(Path("data/sales.db")),
        "task_ids": list(DIAG_TASK_IDS),
        "model": "ollama/qwen3:4b",
        "fixed_settings": {
            "reasoning_effort": "none",
            "temperature": 0.0,
            "seed": 42,
            "emulate_tools": False,
        },
        "config_a": sum_a,
        "config_b": sum_b,
    }
    (report_dir / "diagnostic_v2_report.json").write_text(
        json.dumps(comparison, indent=2), encoding="utf-8"
    )

    all_rows = sum_a["samples"] + sum_b["samples"]
    with (report_dir / "diagnostic_v2_samples.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "config",
                "max_tokens",
                "scenario_id",
                "task_id",
                "language",
                "native_tool_call",
                "tool_selection_ok",
                "argument_ok",
                "tool_exec_ok",
                "tool_result_ok",
                "final_response_ok",
                "csv_ok",
                "end_to_end_ok",
                "output_tokens",
                "total_time_s",
                "observed_tools",
                "failures",
            ],
        )
        writer.writeheader()
        for r in all_rows:
            writer.writerow(
                {
                    **r,
                    "observed_tools": ";".join(r["observed_tools"]),
                    "failures": ";".join(r["failures"]),
                }
            )

    print(
        json.dumps(
            {
                "db_rows": comparison["db_rows_verified"],
                "config_a_overall": sum_a["overall"],
                "config_a_failures": sum_a["failure_counts"],
                "config_a_infra": len(infra_a),
                "config_b_overall": sum_b["overall"],
                "config_b_failures": sum_b["failure_counts"],
                "config_b_infra": len(infra_b),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
