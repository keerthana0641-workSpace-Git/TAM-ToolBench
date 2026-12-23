"""Dataset schemas and Inspect AI dataset loader for TAM-ToolBench."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from inspect_ai.dataset import Sample
from pydantic import BaseModel, Field


class ExpectedCsv(BaseModel):
    filename: str
    required_columns: list[str]
    expected_row_count: int
    expected_values: list[str | float | int]


class ScenarioVariant(BaseModel):
    scenario_id: str
    task_id: str
    language: Literal["en", "ta", "tanglish"]
    instruction: str
    review_status: Literal["baseline", "pending_native_review", "reviewed"]
    reviewer_notes: str = ""


class BenchmarkTask(BaseModel):
    task_id: str
    description: str
    expected_tools: list[str]
    expected_arguments: list[dict[str, Any]] = Field(default_factory=list)
    expected_numbers: list[float] = Field(default_factory=list)
    expected_strings: list[str] = Field(default_factory=list)
    expected_csv: ExpectedCsv | None = None
    variants: list[ScenarioVariant]


class BenchmarkDataset(BaseModel):
    dataset_version: str
    simulated_today: str
    tasks: list[BenchmarkTask]


def load_benchmark_dataset(path: Path) -> BenchmarkDataset:
    """Load and validate the multilingual benchmark dataset JSON."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return BenchmarkDataset.model_validate(raw)


def to_inspect_samples(
    dataset: BenchmarkDataset,
    languages: tuple[str, ...] = ("en", "ta", "tanglish"),
) -> list[Sample]:
    """Convert validated benchmark tasks into Inspect AI Sample objects."""
    samples: list[Sample] = []
    for task in dataset.tasks:
        for variant in task.variants:
            if variant.language not in languages:
                continue
            samples.append(
                Sample(
                    id=variant.scenario_id,
                    input=variant.instruction,
                    target=json.dumps(
                        {
                            "expected_tools": task.expected_tools,
                            "expected_numbers": task.expected_numbers,
                            "expected_strings": task.expected_strings,
                            "expected_csv": (
                                task.expected_csv.model_dump()
                                if task.expected_csv is not None
                                else None
                            ),
                        }
                    ),
                    metadata={
                        "task_id": task.task_id,
                        "scenario_id": variant.scenario_id,
                        "language": variant.language,
                        "review_status": variant.review_status,
                        "expected_tools": task.expected_tools,
                        "expected_arguments": task.expected_arguments,
                        "expected_numbers": task.expected_numbers,
                        "expected_strings": task.expected_strings,
                        "expected_csv": (
                            task.expected_csv.model_dump()
                            if task.expected_csv is not None
                            else None
                        ),
                    },
                )
            )
    return samples
