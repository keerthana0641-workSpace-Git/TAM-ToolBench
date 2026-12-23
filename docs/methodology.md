# Methodology

## 1. Research Motivation & Evaluation Setup

TAM-ToolBench evaluates **cross-lingual tool grounding**—whether a language model that receives a user instruction in English, Tamil script, or Tanglish (Romanized Tamil) can accurately invoke English-schema software tools and produce verified outputs.

In this benchmark setup:
- The **system prompt** and **tool schemas/descriptions** are written in English (reflecting typical API and database tooling).
- The **user instructions** vary across three parallel language variants (`en`, `ta`, `tanglish`) targeting the same underlying task and ground-truth output.
- All database identifiers (`product_name`, `category`, `region`) are canonical English strings.

## 2. Simulated Environment

To avoid external API dependencies and live data drift, evaluation runs against a local, synthetic business environment:
- **Pinned reference date:** `SIMULATED_TODAY = "2026-12-01"` (`src/tam_toolbench/db.py`), so relative phrases such as "last month" map consistently to November 2026 (`2026-11-01` to `2026-11-30`).
- **Synthetic SQLite database:** `data/sales.db` contains 20 deterministic synthetic sales records spanning September–November 2026. `init_sales_db()` verifies row counts and returns early when `overwrite=False` and the database already exists.
- **Constrained and isolated tools:** `src/tam_toolbench/tools.py` exposes three Pydantic-validated Inspect AI `@tool` functions:
  1. `query_sales` — uses read-only SQLite access (`?mode=ro`) with parameterized, allow-listed queries.
  2. `calculator` — uses restricted AST-based arithmetic (`+`, `-`, `*`, `/`, unary `+`/`-`, parentheses); Python `eval()` is not used.
  3. `export_csv` — writes only to filename-sanitized files inside isolated per-sample output directories (`outputs/<run>/<sample_id>/`) bound via `contextvars`.

## 3. Orchestration & Model Configuration

Evaluations use **Inspect AI** (`inspect-ai 0.3.298`) natively with Ollama (`0.40.19`) serving `qwen3:4b` (`Q4_K_M`, ID `359d7dd4bcda`) via its OpenAI-compatible `/v1/chat/completions` endpoint:
- **Native tool calling:** `emulate_tools=False` (structured `tool_calls`, not prompt-based XML/ReAct simulation).
- **Reproducibility settings:** `temperature=0.0` and `seed=42` are used as reproducibility settings, **not** guaranteed deterministic execution. Quantized local inference on Ollama can still exhibit run-to-run variation across turns or runs.
- **Reasoning configuration:** `extra_body={"reasoning": {"effort": "none"}}` disables Ollama's structured reasoning field on `/v1/chat/completions`, as observed in Stage 1 smoke testing. It does **not** disable all model reasoning: `qwen3:4b` continues to emit plain-text step-by-step planning inside message `content` prior to calling tools.
- **Concurrency:** `max_connections=1` is used in batched runs so requests execute sequentially against the local Ollama instance.
- **Turn limit:** `max_turns=8` (`message_limit=16`).
- **Token budget vs. reported usage:** `max_tokens` is a **per-generation** limit applied to each individual model call, whereas `output_tokens` reported in results is **cumulative across all model turns** within a sample.

## 4. Experiment Lineage (Do Not Conflate Runs)

Three distinct experimental records exist in `reports/`:

1. **Phase 0 (`reports/phase0/`):** Exploratory run of all 30 samples (`10` tasks × `3` languages) at `max_tokens=2048` using the initial scorer. `data/sales.db` was created cleanly with 20 rows (`overwrite=True`). Result: `28/30` samples hit `NO_TOOL_CALL` due to `max_tokens=2048` truncation during plain-text planning.
2. **Diagnostic V1 (`reports/diagnostic/`):** Initial 5-task (`T01`, `T02`, `T05`, `T06`, `T07`) × 3-language (`15` samples per config) comparison of `max_tokens=2048` vs. `max_tokens=4096`. **Preserved as historical baseline with two confirmed integrity issues:**
   - `scripts/run_diagnostic_experiment.py` called `init_sales_db(..., overwrite=False)` before the early-return guard existed, duplicating records in `data/sales.db` up to 100 rows.
   - The pre-audit scorer overcounted `INCORRECT_RESULT` on `NO_TOOL_CALL` samples, used permissive subsequence tool matching, did not enforce 1-to-1 call/response pairing, and checked flattened CSV cell presence instead of row-level tuples.
3. **Diagnostic V2 (`reports/diagnostic_v2/`):** Clean rerun of the same 5 tasks (`15` samples per config, `2048` vs. `4096`) into separate directories (`logs/diag_v2_*`, `outputs/diag_v2_*`, `reports/diagnostic_v2/`) using the verified 20-row database and strengthened scorer (`src/tam_toolbench/scorer.py`).

**Important:** Differences between Diagnostic V1 and Diagnostic V2 reflect **data-integrity and scorer-measurement corrections**, not model improvement.

## 5. Infrastructure Interruption Handling

Diagnostic V2 tracks infrastructure interruptions (such as server restarts leaving `status: started` logs with 0 scored samples) in a separate `infrastructure_events` array inside `reports/diagnostic_v2/diagnostic_v2_report.json`. Interrupted runs are excluded from model-failure counts and re-run cleanly into completed batch logs.
