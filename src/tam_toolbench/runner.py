"""Inspect AI task definition and evaluation runner for TAM-ToolBench."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from inspect_ai import Task, eval as inspect_eval
from inspect_ai.model import GenerateConfig, get_model
from inspect_ai.solver import Generate, TaskState, generate, solver, system_message, use_tools

from tam_toolbench.dataset import load_benchmark_dataset, to_inspect_samples
from tam_toolbench.db import SIMULATED_TODAY, init_sales_db, verify_sales_db_row_count
from tam_toolbench.report import export_reports
from tam_toolbench.scorer import tam_toolbench_scorer
from tam_toolbench.tools import calculator, current_output_dir, export_csv, query_sales

SYSTEM_PROMPT = f"""You are a helpful business data assistant with access to three tools:
1. query_sales: Query synthetic sales records from the SQLite database.
2. calculator: Evaluate arithmetic expressions safely.
3. export_csv: Export tabular results to a CSV file.

Environment context:
- Today's simulated date is {SIMULATED_TODAY} (so "last month" is November 2026: 2026-11-01 to 2026-11-30).
- Database values for product_name, category, and region are in English (e.g., "Filter Coffee Powder", "Beverages", "Chennai").
- Always pass English canonical names and YYYY-MM-DD dates to tool arguments, even when the user writes in Tamil or Tanglish.
- Only call export_csv when the user asks to create or export a CSV file.
"""


@solver
def isolate_sample_output(output_root: Path):
    """Prepare a clean per-sample output directory and bind it via ContextVar."""

    async def solve(state: TaskState, generate_fn: Generate) -> TaskState:
        sample_id = str(state.sample_id or state.metadata.get("scenario_id", "default"))
        sample_dir = output_root / sample_id
        if sample_dir.exists():
            shutil.rmtree(sample_dir)
        sample_dir.mkdir(parents=True, exist_ok=True)
        current_output_dir.set(sample_dir)
        return state

    return solve


def build_benchmark_task(
    scenarios_path: Path = Path("data/scenarios.json"),
    db_path: Path = Path("data/sales.db"),
    output_root: Path = Path("outputs/phase0"),
    languages: tuple[str, ...] = ("en", "ta", "tanglish"),
    task_ids: tuple[str, ...] | None = None,
    max_turns: int = 8,
) -> Task:
    """Build the Inspect AI Task for TAM-ToolBench."""
    init_sales_db(db_path, overwrite=True)
    verify_sales_db_row_count(db_path)
    dataset = load_benchmark_dataset(scenarios_path)
    samples = to_inspect_samples(dataset, languages=languages)
    if task_ids is not None:
        samples = [s for s in samples if s.metadata and s.metadata.get("task_id") in task_ids]

    return Task(
        dataset=samples,
        solver=[
            isolate_sample_output(output_root),
            system_message(SYSTEM_PROMPT),
            use_tools(
                query_sales(db_path),
                calculator(),
                export_csv(),
            ),
            generate(),
        ],
        scorer=tam_toolbench_scorer(output_root=output_root, max_turns=max_turns),
        message_limit=max_turns * 2,
    )


def run_phase0(
    model_name: str = "ollama/qwen3:4b",
    scenarios_path: Path = Path("data/scenarios.json"),
    db_path: Path = Path("data/sales.db"),
    output_root: Path = Path("outputs/phase0"),
    log_dir: Path = Path("logs/phase0"),
    report_dir: Path = Path("reports/phase0"),
    languages: tuple[str, ...] = ("en", "ta", "tanglish"),
    task_ids: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Run Phase 0 evaluation with Thinking OFF and export reports."""
    config = GenerateConfig(
        temperature=0.0,
        seed=42,
        max_tokens=2048,
        max_connections=1,
        extra_body={"reasoning": {"effort": "none"}},
    )
    model = get_model(model_name, config=config, emulate_tools=False)
    task = build_benchmark_task(
        scenarios_path=scenarios_path,
        db_path=db_path,
        output_root=output_root,
        languages=languages,
        task_ids=task_ids,
    )
    logs = inspect_eval(
        task,
        model=model,
        log_dir=str(log_dir),
        display="plain",
    )
    return export_reports(logs[0], report_dir=report_dir, model_config=config.model_dump(exclude_none=True))
