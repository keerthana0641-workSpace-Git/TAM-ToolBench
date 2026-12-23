"""Resumable runner for Phase 0: runs remaining unscored samples in small batches."""

from __future__ import annotations

import glob
import json
from pathlib import Path

from inspect_ai import Task, eval as inspect_eval
from inspect_ai.log import read_eval_log
from inspect_ai.model import GenerateConfig, get_model
from inspect_ai.solver import generate, system_message, use_tools

from tam_toolbench.dataset import load_benchmark_dataset, to_inspect_samples
from tam_toolbench.db import init_sales_db
from tam_toolbench.report import export_reports
from tam_toolbench.runner import SYSTEM_PROMPT, isolate_sample_output
from tam_toolbench.scorer import tam_toolbench_scorer
from tam_toolbench.tools import calculator, export_csv, query_sales


def main(batch_size: int = 4) -> None:
    log_dir = Path("logs/phase0")
    output_root = Path("outputs/phase0")
    report_dir = Path("reports/phase0")
    db_path = init_sales_db(Path("data/sales.db"), overwrite=True)
    dataset = load_benchmark_dataset(Path("data/scenarios.json"))
    all_samples = to_inspect_samples(dataset)

    scored_ids: set[str] = set()
    existing_logs = []
    for p in sorted(glob.glob(str(log_dir / "*.eval"))):
        lg = read_eval_log(p)
        existing_logs.append(lg)
        for s in lg.samples or []:
            if s.scores:
                scored_ids.add(str(s.id))

    remaining = [s for s in all_samples if str(s.id) not in scored_ids]
    print(f"Already scored: {len(scored_ids)}/30. Remaining: {len(remaining)}.")

    config = GenerateConfig(
        temperature=0.0,
        seed=42,
        max_tokens=2048,
        max_connections=1,
        extra_body={"reasoning": {"effort": "none"}},
    )
    model = get_model("ollama/qwen3:4b", config=config, emulate_tools=False)

    for i in range(0, len(remaining), batch_size):
        batch = remaining[i : i + batch_size]
        batch_ids = [str(s.id) for s in batch]
        print(f"Running batch {i // batch_size + 1}: {batch_ids}", flush=True)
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
        new_logs = inspect_eval(
            task,
            model=model,
            log_dir=str(log_dir),
            display="plain",
        )
        existing_logs.extend(new_logs)
        export_reports(
            existing_logs,
            report_dir=report_dir,
            model_config=config.model_dump(exclude_none=True),
        )

    rep = export_reports(
        existing_logs,
        report_dir=report_dir,
        model_config=config.model_dump(exclude_none=True),
    )
    print(
        json.dumps(
            {k: rep[k] for k in ("model", "status", "overall", "by_language", "failure_counts")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
