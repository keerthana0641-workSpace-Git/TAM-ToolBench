# TAM-ToolBench

An open-source AI agent evaluation and benchmarking toolkit for testing multilingual tool-execution reliability across **Tamil**, **Tanglish** (Romanized Tamil), and **English**.

> **Status:** Early research / proof-of-concept (Phase 0 complete + controlled diagnostic completed). Not production-ready. Tamil and Tanglish scenario translations are marked `pending_native_review` and have not yet been validated by a native speaker.

## Purpose

Understanding a multilingual user request does not guarantee correct software execution. TAM-ToolBench evaluates whether AI agents using native tool calling can select the right tools, supply valid canonical arguments, execute safely, and produce verified outputs (including CSV files) across parallel English, Tamil, and Tanglish instructions.

## Supported Languages

- **English (`en`)** — baseline reference instructions
- **Tamil (`ta`)** — Tamil script instructions (`pending_native_review`)
- **Tanglish (`tanglish`)** — Romanized Tamil / code-mixed instructions (`pending_native_review`)

## Key Features

- **Deterministic synthetic database:** Fixed 20-row SQLite sales database (`data/sales.db`) spanning Sep–Nov 2026 with a pinned simulated date (`SIMULATED_TODAY = "2026-12-01"`).
- **Three Pydantic-validated tools:**
  - `query_sales` — read-only, parameterized SQLite queries (no raw SQL from the model)
  - `calculator` — safe AST-based arithmetic evaluation (no `eval()`)
  - `export_csv` — path-restricted CSV export into per-sample isolated output directories
- **10 parallel business tasks (30 samples):** Covering 1-tool, 2-tool, and 3-tool workflows (`data/scenarios.json`) with complete row-level ground-truth CSV definitions.
- **Deterministic scorer & failure taxonomy:** Exact tool-sequence checking, 1-to-1 argument and tool-response verification, strict CSV header/row/extra-file validation, separated `tool_result_ok` and `final_response_ok` metrics, and primary vs. downstream failure isolation.
- **Note on CSV-task `final_response_ok`:** For user-facing answer tasks (`expected_csv: null`), `final_response_ok` requires the expected numbers/strings in the final assistant text. For CSV-export tasks, `final_response_ok` currently requires only a non-empty final response, while actual data correctness is enforced strictly on the exported CSV file.

## Technology Stack

- **Python 3.12+** (tested on Python 3.13.3)
- **uv** for environment and dependency management
- **Inspect AI** for evaluation orchestration and native tool calling
- **Ollama** for local model execution (`qwen3:4b`)
- **SQLite** for synthetic business data
- **Pydantic** for schema and argument validation
- **pytest** for automated unit and regression tests

## Installation

```bash
git clone https://github.com/keerthana0641-workSpace-Git/TAM-ToolBench.git
cd TAM-ToolBench
uv sync --extra dev
```

Pull the baseline local model with Ollama:

```bash
ollama pull qwen3:4b
```

Run the automated test suite:

```bash
uv run pytest -v
```

## Current Experimental Status

All reported runs used `ollama/qwen3:4b` (Q4_K_M), native tool calling (`emulate_tools=False`), Thinking OFF (`reasoning: {"effort": "none"}`), `temperature=0.0`, and `seed=42`.

- **Phase 0 Exploratory Run** (`reports/phase0/`, 30 samples, `max_tokens=2048`):
  - Overall End-to-End Success: **6.67% (2/30)** — English 1/10, Tamil 1/10, Tanglish 0/10
  - Primary failure: `NO_TOOL_CALL` (28/30) due to plain-text reasoning hitting `max_tokens=2048` before emitting a tool call.
- **Clean V2 Diagnostic Rerun** (`reports/diagnostic_v2/`, 5 tasks × 3 languages = 15 samples per config, verified 20-row DB, strengthened scorer):
  - **Config A (`max_tokens=2048`):** Native tool-call rate **20.0% (3/15)**, End-to-End Success **20.0% (3/15)**, Avg latency **138.51s**
  - **Config B (`max_tokens=4096`):** Native tool-call rate **86.7% (13/15)**, Tool-Execution Success **73.3% (11/15)**, Tool-Result Correctness **60.0% (9/15)**, CSV Correctness **55.6% (5/9)**, End-to-End Success **33.3% (5/15)**, Avg latency **315.32s**
  - Sample size is small and exploratory; Tamil and Tanglish translations await native-speaker review (`reports/diagnostic/translation_review.csv`).

## Repository Structure

```text
├── data/
│   ├── sales.db          # 20-row deterministic synthetic SQLite DB
│   └── scenarios.json    # 10 tasks x 3 languages (30 samples)
├── reports/
│   ├── phase0/           # Phase 0 JSON/CSV reports
│   ├── diagnostic/       # Original V1 diagnostic reports + translation review sheet
│   └── diagnostic_v2/    # Clean V2 diagnostic reports (20-row DB + strengthened scorer)
├── scripts/              # Evaluation & smoke-test scripts
├── src/tam_toolbench/    # Core DB, tools, dataset, scorer, runner, and reporter
├── tests/                # pytest unit & regression tests (17 tests)
├── pyproject.toml
└── uv.lock
```

## License

Apache License 2.0 (subject to dependency and dataset review).
