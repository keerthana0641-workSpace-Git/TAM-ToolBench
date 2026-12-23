# Contributing to TAM-ToolBench

> **Licensing notice:** A repository `LICENSE` file has not yet been selected. Until a license is added, please discuss external redistribution or reuse with the repository maintainer before submitting or reusing materials.

## Local Setup

```bash
uv sync --extra dev
uv run pytest -v
```

## Ways to Contribute

### 1. Native-Speaker Translation Review (Highest Priority)
All 20 Tamil (`ta`) and Tanglish (`tanglish`) variants are currently marked `pending_native_review`.
- Review `reports/diagnostic/translation_review.csv` alongside `data/scenarios.json`.
- Check that the intended business operation, date ranges, sorting/limits, and "do not create a CSV" constraints match the English baseline.
- Keep canonical technical identifiers (product names, categories, regions, column names, and `.csv` filenames) in English.
- **Do not** alter translations solely because a model failed them; review linguistic accuracy independently of model outputs.

### 2. Adding Scenarios or Code Changes
- Use **synthetic data only**—never add real business records, credentials, or private information.
- Keep tasks deterministic relative to `SIMULATED_TODAY` (`src/tam_toolbench/db.py`).
- Every CSV-producing scenario must specify complete row-level `expected_values` matching `expected_row_count * len(required_columns)`.
- Add or update `pytest` unit tests under `tests/` and confirm `uv run pytest -v` passes.
- Do not commit `.venv/`, `.env`, secrets, `logs/`, `outputs/`, or `*.eval` files.
