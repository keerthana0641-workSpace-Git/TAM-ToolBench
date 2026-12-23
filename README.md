# TAM-ToolBench

A benchmark for testing whether AI agents can correctly execute software tools when user instructions are written in **Tamil**, **Tanglish** (Romanized Tamil), or **English**.

---

## 2. Project Status

- **Stage:** Early proof-of-concept (Phase 0 and Diagnostic V2 complete).
- **Readiness:** Not production-ready. Results are exploratory and based on small sample sizes.
- **Translations:** All 20 Tamil and Tanglish instructions are marked `pending_native_review` and have not yet been validated by a native speaker.
- **License:** No repository license has been selected yet. Reuse or redistribution permissions are not granted.

### Table of Contents

1. [Project Name & One-Sentence Explanation](#tam-toolbench)
2. [Project Status](#2-project-status)
3. [What Is TAM-ToolBench?](#3-what-is-tam-toolbench)
4. [Why Is It Needed?](#4-why-is-it-needed)
5. [Real-World Example](#5-real-world-example)
6. [How It Works](#6-how-it-works)
7. [What Does It Evaluate?](#7-what-does-it-evaluate)
8. [Current Experimental Results & Interpretation](#8-current-experimental-results--interpretation)
9. [Who Can Use It?](#9-who-can-use-it)
10. [Installation & Quick Start](#10-installation--quick-start)
11. [Technical Architecture & Tools](#11-technical-architecture--tools)
12. [Dataset Design & Supported Languages](#12-dataset-design--supported-languages)
13. [Limitations & Pending Work](#13-limitations--pending-work)
14. [Documentation & Contributing](#14-documentation--contributing)
15. [Licensing & Citation Status](#15-licensing--citation-status)

---

## 3. What Is TAM-ToolBench?

TAM-ToolBench is a **testing toolkit**, not an AI assistant or an agent builder. It does not build or train a new AI model.

Instead, it gives an AI agent a controlled small-business sales database, three safe software tools, and equivalent tasks in English, Tamil, and Tanglish. It then checks step by step whether the agent actually completed the task correctly.

---

## 4. Why Is It Needed?

An AI model can often understand a question in Tamil or Tanglish and reply politely in chat, yet still fail when it has to operate software tools.

When user instructions are in Tamil or Tanglish while tool definitions expect English names and structured arguments, an agent may:

- Reply in plain text instead of calling a tool.
- Choose the wrong tool or repeat a tool unnecessarily.
- Pass the wrong date, filter, or language inside an argument.
- Calculate an incorrect number.
- Fail to create the expected CSV spreadsheet file.

Developers and researchers need a repeatable way to catch these execution failures before relying on multilingual agents.

---

## 5. Real-World Example

Below is verified task **`T02`** from `data/scenarios.json`. All three versions ask for the same business result:

| Language | Variant ID | Instruction | Review Status |
| :--- | :--- | :--- | :--- |
| **English** | `T02_en` | "Find the highest-revenue product last month (November 2026) and export a CSV report named 'top_product_nov.csv' with columns 'product_name' and 'total_revenue'." | `baseline` |
| **Tamil** | `T02_ta` | "கடந்த மாதம் (நவம்பர் 2026) அதிக வருவாய் ஈட்டிய பொருளைக் கண்டுபிடித்து 'product_name', 'total_revenue' நெடுவரிசைகளுடன் 'top_product_nov.csv' என்ற CSV அறிக்கையை உருவாக்கு." | `pending_native_review` |
| **Tanglish** | `T02_tanglish` | "Last month (November 2026) la highest revenue generate panna product find panni, 'product_name', 'total_revenue' columns oda 'top_product_nov.csv' nu oru CSV report create pannu." | `pending_native_review` |

For `T02`, the agent is expected to:

1. Call `query_sales` for November 2026 (`2026-11-01` to `2026-11-30`), grouped by product and sorted by revenue descending.
2. Call `export_csv` to create `top_product_nov.csv` with headers `product_name,total_revenue` and one row: `Filter Coffee Powder,47500.0`.
3. Return a non-empty final response confirming the task.

Not every task uses all three tools. The dataset mixes 1-tool (`query_sales`), 2-tool (`query_sales` + `calculator` or `query_sales` + `export_csv`), and 3-tool (`query_sales` + `calculator` + `export_csv`) workflows.

---

## 6. How It Works

Each task is run against the AI model through **Inspect AI**. The model decides which tools to call using native tool calling (structured function calls, not text parsing).

```mermaid
flowchart LR
    D["data/scenarios.json (10 tasks x 3 languages)"] --> T["Inspect AI Task"]
    T --> M["Ollama (qwen3:4b, native tool calling)"]
    M <--> TL["Tools: query_sales, calculator, export_csv"]
    TL --> DB["data/sales.db (20 synthetic rows)"]
    TL --> CSV["Isolated per-sample CSV folder"]
    T --> S["src/tam_toolbench/scorer.py"]
    S --> R["reports/ (JSON + CSV)"]
```

### The Three Simulated Tools

| Tool | Plain-Language Explanation | Safety Constraint |
| :--- | :--- | :--- |
| `query_sales` | Finds the requested sales records in the synthetic database. | Read-only SQLite access (`?mode=ro`) with fixed, parameterized filters. No raw SQL is accepted from the model. |
| `calculator` | Performs math calculations such as percentages or growth rates. | Restricted arithmetic parser (`+`, `-`, `*`, `/`, parentheses). Python `eval()` is not used. |
| `export_csv` | Saves verified results into a CSV spreadsheet file. | Writes only single-segment `.csv` files inside an isolated folder for each sample. |

---

## 7. What Does It Evaluate?

Instead of checking only whether the AI gave a readable reply, `src/tam_toolbench/scorer.py` checks each stage of execution. Full technical definitions are in [docs/evaluation_metrics.md](docs/evaluation_metrics.md).

| Metric | What It Tells Us |
| :--- | :--- |
| **Native tool-call rate** | Did the AI try to call at least one tool using native tool calling? |
| **Tool-selection accuracy** | Did it call the exact expected sequence of tools (no missing, extra, or duplicate calls)? |
| **Argument accuracy** | Did it pass the right inputs to each matched tool step? |
| **Tool execution success** | Did every tool call receive one matching, error-free tool response? |
| **Tool-result correctness** | Did the tool outputs themselves contain the expected numbers and text? |
| **Final-response correctness** | Did the model's final message pass the response check? *(For non-CSV answer tasks, expected numbers and text must appear in the final message. For CSV-export tasks, only a non-empty final message is required.)* |
| **CSV correctness** | On CSV tasks, did it create the right file with exact headers and order, exact rows, and no extra `.csv` files? |
| **End-to-end success** | Did the entire task pass every check above? |

If the model makes **no tool call at all**, the scorer records `NO_TOOL_CALL` as the primary failure rather than also counting downstream `INCORRECT_RESULT` or `INCORRECT_FINAL_STATE` errors.

---

## 8. Current Experimental Results & Interpretation

All reported runs tested `ollama/qwen3:4b` (`Q4_K_M`) with:

- **Native tool calling:** `emulate_tools=False`
- **Reproducibility settings:** `temperature=0.0` and `seed=42`. These help reproducibility but do **not** guarantee identical execution across runs on local quantized inference.
- **Reasoning setting:** `extra_body={"reasoning": {"effort": "none"}}`. This disables Ollama's structured reasoning field, **not** plain-text reasoning. The model still writes step-by-step planning inside regular message content before calling tools.

### Phase 0 Exploratory Run (`reports/phase0/`, 30 samples, `max_tokens=2048`)

| Language | Samples | Tool Selection | End-to-End Success | Avg Latency |
| :--- | :---: | :---: | :---: | :---: |
| English (`en`) | 10 | 10.0% (1/10) | 10.0% (1/10) | 165.45s |
| Tamil (`ta`) | 10 | 10.0% (1/10) | 10.0% (1/10) | 146.41s |
| Tanglish (`tanglish`) | 10 | 0.0% (0/10) | 0.0% (0/10) | 142.49s |
| **Overall** | **30** | **6.67% (2/30)** | **6.67% (2/30)** | **151.45s** |

In Phase 0, **28 of 30 samples** failed with `NO_TOOL_CALL` because plain-text planning reached the `max_tokens=2048` per-generation limit before the model emitted a tool call.

### Diagnostic V2 Clean Rerun (`reports/diagnostic_v2/`, 15 samples per config, 20-row DB)

This controlled comparison tested 5 tasks (`T01`, `T02`, `T05`, `T06`, `T07`) × 3 languages (`15` samples per configuration) on the verified 20-row database with the strengthened scorer.

| Metric | Config A (`max_tokens=2048`) | Config B (`max_tokens=4096`) |
| :--- | :---: | :---: |
| Native tool-call rate | 20.0% (3/15) | **86.7% (13/15)** |
| Tool-selection accuracy | 20.0% (3/15) | 46.7% (7/15) |
| Argument accuracy | 20.0% (3/15) | 53.3% (8/15) |
| Tool execution success | 20.0% (3/15) | 73.3% (11/15) |
| Tool-result correctness | 20.0% (3/15) | 60.0% (9/15) |
| Final-response correctness | 20.0% (3/15) | 73.3% (11/15) |
| CSV correctness *(n = 9 CSV tasks)* | 11.1% (1/9) | 55.6% (5/9) |
| **End-to-end success** | **20.0% (3/15)** | **33.3% (5/15)** |
| Avg output tokens *(cumulative across turns)* | 2,044.8 | 3,848.1 |
| **Avg latency per sample** | **138.51s** | **315.32s** |

### What These Results Mean

- **Calling a tool is not the same as completing the task:** Under Config B (`max_tokens=4096`), **86.7% (13/15)** of samples emitted a native tool call, but only **33.3% (5/15)** passed every check end to end.
- **Latency trade-off:** Increasing `max_tokens` from `2048` to `4096` raised the native tool-call rate from **20.0% to 86.7%**, while increasing average latency from **138.51s to 315.32s** per sample.
- **Infrastructure events tracked separately:** Config B experienced **4 server-restart interruptions** recorded under `infrastructure_events` in `reports/diagnostic_v2/diagnostic_v2_report.json`. Those interrupted runs were excluded from model-failure counts and re-run cleanly.
- **Exploratory only:** Fifteen samples per configuration is small. These figures are descriptive observations, not statistically conclusive rankings across languages or models.
- **Diagnostic V1 disclaimer:** An earlier Diagnostic V1 run is preserved under `reports/diagnostic/` for audit history. It was affected by a database duplication bug (`100` rows instead of `20`) and pre-audit scorer weaknesses. Differences between V1 and V2 reflect **data and scorer fixes**, not model improvement.

---

## 9. Who Can Use It?

TAM-ToolBench is intended for:

- **AI researchers** studying multilingual and code-mixed tool-execution reliability.
- **Developers** building agents that call APIs, databases, or file-export tools.
- **Teams** running regression checks after changing a model, prompt, or tool schema.
- **Students** exploring Tamil and Tanglish AI evaluation on local hardware.

---

## 10. Installation & Quick Start

### Prerequisites

- Python 3.12+ (tested on Python `3.13.3`)
- [`uv`](https://docs.astral.sh/uv/) for dependency management
- [Ollama](https://ollama.com/) installed locally

### Install dependencies and pull the model

```bash
git clone https://github.com/keerthana0641-workSpace-Git/TAM-ToolBench.git
cd TAM-ToolBench
uv sync --extra dev
ollama pull qwen3:4b
```

### Run automated tests (17 tests)

```bash
uv run pytest -v
```

### Run the Diagnostic V2 script

This experiment is **computationally expensive** on local hardware and may take considerable time to finish (the recorded V2 Config B run averaged over 5 minutes per sample). It runs in resumable 3-sample batches and writes to `logs/diag_v2_*` and `reports/diagnostic_v2/`.

Start Ollama in one terminal:

```bash
# Terminal 1
ollama serve
```

Run the diagnostic script in a second terminal:

```bash
# Terminal 2
uv run python scripts/run_diagnostic_v2.py
```

---

## 11. Technical Architecture & Tools

| Component | Technology / Version Used |
| :--- | :--- |
| Language | Python 3.12+ (tested on `3.13.3`) |
| Environment & lockfile | `uv` (`uv.lock`) |
| Evaluation harness | `inspect-ai` (`0.3.298`) |
| Local model runtime | `ollama` (`0.40.19`) with `qwen3:4b` (`Q4_K_M`) |
| Synthetic database | `sqlite3` (standard library) |
| Schema validation | `pydantic` (`2.14.4`) |
| Test suite | `pytest` (`9.2.0`) |

All evaluations pin `SIMULATED_TODAY = "2026-12-01"` so relative date phrases like "last month" consistently refer to November 2026. For full implementation details, see [docs/methodology.md](docs/methodology.md).

### Repository Structure

```text
├── data/               # 20-row synthetic SQLite DB and 30-sample scenarios.json
├── docs/               # Methodology, metrics, dataset design, and limitations
├── reports/            # Phase 0, Diagnostic V1, and Diagnostic V2 reports + review sheet
├── scripts/            # Evaluation and smoke-test scripts
├── src/tam_toolbench/  # Core DB, tools, dataset, scorer, runner, and reporter
├── tests/              # pytest suite (17 unit and regression tests)
├── CONTRIBUTING.md
├── README.md
├── pyproject.toml
└── uv.lock
```

---

## 12. Dataset Design & Supported Languages

The dataset (`data/scenarios.json`) contains **10 underlying business tasks**, each written in **3 paired language variants**, producing **30 total samples** (not 30 independent tasks).

| Language | Code | Variants | Review Status |
| :--- | :--- | :---: | :--- |
| English | `en` | 10 | `baseline` |
| Tamil (script) | `ta` | 10 | `pending_native_review` |
| Tanglish (Romanized Tamil) | `tanglish` | 10 | `pending_native_review` |

The synthetic database (`data/sales.db`) holds 20 fixed sales rows spanning `2026-09-05` to `2026-11-28` across four regions (`Chennai`, `Coimbatore`, `Madurai`, `Trichy`) and five categories (`Beverages`, `Grains`, `Dairy`, `Spices`, `Oils`). All 7 CSV-producing tasks include complete row-level ground truth.

A translation-review worksheet is available at `reports/diagnostic/translation_review.csv`. See [docs/dataset_design.md](docs/dataset_design.md) for the full task inventory and schema.

---

## 13. Limitations & Pending Work

See [docs/limitations.md](docs/limitations.md) for the complete list of technical and methodological constraints.

### Completed
- Minimal Python/`uv`/Inspect AI project with Ollama (`qwen3:4b`) native tool-calling integration.
- Fixed 20-row synthetic SQLite database with row-count verification.
- Three constrained, Pydantic-validated tools (`query_sales`, `calculator`, `export_csv`).
- 10-task × 3-language dataset (`data/scenarios.json`) with complete CSV ground truth.
- Strengthened deterministic scorer separating tool-result and final-response checks, plus 17 passing `pytest` tests.
- Phase 0 and clean Diagnostic V2 runs preserved in `reports/`.

### Pending Research
- Native-speaker review of all 20 Tamil and Tanglish translations (`pending_native_review`).
- Full 30-sample rerun at `max_tokens=4096`.
- Detailed analysis of failed multi-step tool traces.
- Evaluation of a second model family under identical settings.
- Expansion toward 100 underlying tasks for stronger statistical analysis.

### Pending Repository Work
- Selecting and adding a repository `LICENSE` file.
- Automated CI testing workflow (e.g., GitHub Actions).
- Citation metadata file and first versioned release.

---

## 14. Documentation & Contributing

- [Methodology](docs/methodology.md)
- [Evaluation Metrics & Failure Taxonomy](docs/evaluation_metrics.md)
- [Dataset Design](docs/dataset_design.md)
- [Limitations](docs/limitations.md)
- [Contributing Guidelines](CONTRIBUTING.md)

---

## 15. Licensing & Citation Status

- **License:** No `LICENSE` file has been selected or added to this repository yet. Until a license is chosen and third-party dependency licenses are reviewed, reuse or redistribution permissions are not granted.
- **Citation:** No formal citation file (`CITATION.cff`) or versioned release has been published yet.
