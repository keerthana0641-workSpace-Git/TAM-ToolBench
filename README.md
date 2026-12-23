# TAM-ToolBench

A research evaluation and benchmarking toolkit for testing AI agent tool-execution reliability across **Tamil**, **Tanglish** (Romanized Tamil), and **English**.

> **Status:** Early proof-of-concept (Phase 0 and Diagnostic V2 complete). Not production-ready. All 20 Tamil and Tanglish scenario translations remain `pending_native_review`. A repository license has not yet been selected.

## Research Motivation & Objectives

Understanding a multilingual instruction does not guarantee accurate software execution. When user instructions are written in Tamil script or Tanglish while tool schemas expect English identifiers, small local models may omit tool calls, call the wrong tool sequence, pass incorrect arguments, or fail to create valid output files.

TAM-ToolBench provides:
1. Parallel English, Tamil, and Tanglish business reporting tasks grounded to a single synthetic database.
2. Three safe, Pydantic-validated simulated tools exposed via native tool calling.
3. Deterministic ground-truth scoring covering tool selection, arguments, execution responses, tool results, final responses, and CSV artifacts.
4. Reproducible JSON and CSV reports with an explicit failure taxonomy.

## Supported Languages

| Language | Code | Variants in `data/scenarios.json` | Review Status |
| :--- | :--- | :---: | :--- |
| English | `en` | 10 | `baseline` |
| Tamil (script) | `ta` | 10 | `pending_native_review` |
| Tanglish (Romanized Tamil) | `tanglish` | 10 | `pending_native_review` |

## Architecture & Workflow

```mermaid
flowchart LR
    D["data/scenarios.json (30 samples)"] --> T["Inspect AI Task"]
    T --> M["Ollama (qwen3:4b, native tool calling)"]
    M <--> TL["Tools: query_sales, calculator, export_csv"]
    TL --> DB["data/sales.db (20 rows, read-only)"]
    TL --> CSV["Isolated per-sample CSV dir"]
    T --> S["src/tam_toolbench/scorer.py"]
    S --> R["reports/ (JSON + CSV)"]
```

- **Database:** `data/sales.db` — 20 synthetic rows (Sep–Nov 2026) with pinned `SIMULATED_TODAY = "2026-12-01"`.
- **Tools (`src/tam_toolbench/tools.py`):**
  - `query_sales`: parameterized, allow-listed read-only SQLite queries (no raw SQL).
  - `calculator`: safe AST-parsed arithmetic evaluator (no `eval()`).
  - `export_csv`: path-restricted CSV export isolated per sample ID.
- **Orchestration (`src/tam_toolbench/runner.py`):** Inspect AI (`emulate_tools=False`, Ollama `/v1/chat/completions`, `max_connections=1`, `max_turns=8`).

## Technology Stack

- Python 3.12+ (tested on Python `3.13.3`)
- `uv` (`uv.lock`)
- `inspect-ai` (`0.3.298`)
- `ollama` (`0.40.19`) with `qwen3:4b` (`Q4_K_M`)
- `sqlite3` (standard library)
- `pydantic` (`2.14.4`)
- `pytest` (`9.2.0`)

## Installation & Execution

```bash
git clone https://github.com/keerthana0641-workSpace-Git/TAM-ToolBench.git
cd TAM-ToolBench
uv sync --extra dev
```

Pull the baseline local model:

```bash
ollama pull qwen3:4b
```

Run the automated test suite (17 tests):

```bash
uv run pytest -v
```

Run the V2 diagnostic script (resumable 3-sample batches, writes to `logs/diag_v2_*` and `reports/diagnostic_v2/`). Start `ollama serve` in one terminal, then run the diagnostic command in a second terminal. Note that this experiment is computationally expensive on local hardware and may take considerable time to complete:

```bash
# Terminal 1
ollama serve
```

```bash
# Terminal 2
uv run python scripts/run_diagnostic_v2.py
```

## Evaluation Metrics Summary

Full definitions verified against `src/tam_toolbench/scorer.py` are documented in [docs/evaluation_metrics.md](docs/evaluation_metrics.md):
- `native_tool_call_rate` — fraction of samples emitting at least one native `tool_call`.
- `tool_selection_accuracy` — exact match against `expected_tools` sequence.
- `argument_accuracy` — 1-to-1 step matching of required argument values.
- `tool_execution_success` — 1-to-1 `tool_call_id` to error-free `ChatMessageTool` response.
- `tool_result_correctness` (`tool_result_ok`) vs. `final_response_correctness` (`final_response_ok`).
- `csv_correctness` — exact header order, row count, row-level tuple matching, and no extra `.csv` files.
- `end_to_end_success` — requires all checks above to pass.
- Primary vs. downstream failure isolation (`NO_TOOL_CALL` does not overcount `INCORRECT_RESULT`).

## Experimental Results

All runs used `ollama/qwen3:4b`, native tool calling (`emulate_tools=False`), reproducibility settings `temperature=0.0` and `seed=42` (not guaranteed deterministic execution), and `extra_body={"reasoning": {"effort": "none"}}` (disables Ollama's structured reasoning field, not plain-text reasoning inside message content).

### 1. Phase 0 Exploratory Run (`reports/phase0/`, n = 30, `max_tokens=2048`)

| Language | Samples | Tool Selection | End-to-End Success | Avg Latency |
| :--- | :---: | :---: | :---: | :---: |
| English (`en`) | 10 | 10.0% (1/10) | 10.0% (1/10) | 165.45s |
| Tamil (`ta`) | 10 | 10.0% (1/10) | 10.0% (1/10) | 146.41s |
| Tanglish (`tanglish`) | 10 | 0.0% (0/10) | 0.0% (0/10) | 142.49s |
| **Overall** | **30** | **6.67% (2/30)** | **6.67% (2/30)** | **151.45s** |

Primary failure: `NO_TOOL_CALL` (`28/30`), caused by plain-text planning exhausting `max_tokens=2048` before emitting tool calls.

### 2. Diagnostic V2 Clean Rerun (`reports/diagnostic_v2/`, n = 15 per config, 20-row DB)

Tested tasks `T01`, `T02`, `T05`, `T06`, `T07` × `en`, `ta`, `tanglish` using the verified 20-row database and strengthened scorer. *(The earlier Diagnostic V1 run in `reports/diagnostic/` is preserved separately for audit history and was affected by a 100-row DB duplication bug and pre-audit scorer; V1-to-V2 differences are measurement/data fixes, not model improvement.)*

| Metric | Config A (`max_tokens=2048`) | Config B (`max_tokens=4096`) |
| :--- | :---: | :---: |
| Native Tool-Call Rate | 20.0% (3/15) | 86.7% (13/15) |
| Tool-Selection Accuracy | 20.0% (3/15) | 46.7% (7/15) |
| Argument Accuracy | 20.0% (3/15) | 53.3% (8/15) |
| Tool Execution Success | 20.0% (3/15) | 73.3% (11/15) |
| Tool-Result Correctness | 20.0% (3/15) | 60.0% (9/15) |
| Final-Response Correctness | 20.0% (3/15) | 73.3% (11/15) |
| CSV Correctness *(n=9 CSV tasks)* | 11.1% (1/9) | 55.6% (5/9) |
| End-to-End Success | 20.0% (3/15) | 33.3% (5/15) |
| Avg Output Tokens (cumulative across turns) | 2,044.8 | 3,848.1 |
| Avg Latency | 138.51s | 315.32s |

Config B recorded 4 server-restart interruptions in `infrastructure_events` (tracked separately from model failures and re-run cleanly).

**Diagnostic V2 trade-off (exploratory, n = 15):** Increasing `max_tokens` from `2048` to `4096` improved native tool-call rate from **20.0% to 86.7%**, while increasing average latency from **138.51s to 315.32s** per sample. Because the sample size is small and exploratory, these figures are descriptive observations rather than statistically conclusive results.

## Limitations & Future Work

- Sample sizes are small and exploratory (Phase 0: 30 samples; Diagnostic V2: 15 samples per config).
- All 20 Tamil and Tanglish translations await native-speaker review (`reports/diagnostic/translation_review.csv`).
- Only one model (`qwen3:4b`) has been tested so far.
- See [docs/limitations.md](docs/limitations.md) for the full list of technical and methodological limitations.
- Planned next steps (pending review): native-speaker translation validation, full 30-sample rerun at `max_tokens=4096`, expansion toward 100 tasks, and adding a second model family under identical settings.

## Documentation

- [Methodology](docs/methodology.md)
- [Evaluation Metrics & Failure Taxonomy](docs/evaluation_metrics.md)
- [Dataset Design](docs/dataset_design.md)
- [Limitations](docs/limitations.md)
- [Contributing Guidelines](CONTRIBUTING.md)

## Licensing Status

No `LICENSE` file has been selected or added to this repository yet. License choice and third-party dependency license review are pending; reuse or redistribution permissions are not yet granted.
