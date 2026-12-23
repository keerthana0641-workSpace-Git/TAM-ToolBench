"""Unit tests for dataset schema and multilingual completeness."""

from __future__ import annotations

from pathlib import Path

from tam_toolbench.dataset import load_benchmark_dataset, to_inspect_samples


def test_scenarios_dataset_has_30_balanced_samples() -> None:
    dataset = load_benchmark_dataset(Path("data/scenarios.json"))
    assert len(dataset.tasks) == 10

    samples = to_inspect_samples(dataset)
    assert len(samples) == 30

    ids = [s.id for s in samples]
    assert len(set(ids)) == 30

    langs = [s.metadata["language"] for s in samples if s.metadata]
    assert langs.count("en") == 10
    assert langs.count("ta") == 10
    assert langs.count("tanglish") == 10


def test_all_csv_scenarios_have_complete_ground_truth() -> None:
    dataset = load_benchmark_dataset(Path("data/scenarios.json"))
    csv_tasks = [t for t in dataset.tasks if t.expected_csv is not None]
    assert len(csv_tasks) == 7

    for task in csv_tasks:
        ec = task.expected_csv
        assert ec is not None
        num_cols = len(ec.required_columns)
        assert num_cols > 0
        assert ec.expected_row_count > 0
        assert len(ec.expected_values) == ec.expected_row_count * num_cols, (
            f"{task.task_id} has incomplete expected_values: "
            f"{len(ec.expected_values)} != {ec.expected_row_count} * {num_cols}"
        )
