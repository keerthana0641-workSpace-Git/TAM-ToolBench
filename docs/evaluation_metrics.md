# Evaluation Metrics & Failure Taxonomy

All metrics below are verified against `src/tam_toolbench/scorer.py` and `scripts/run_diagnostic_v2.py`.

## 1. Core Metrics

| Metric | Key in Code / Report | Exact Definition |
| :--- | :--- | :--- |
| **Native Tool-Call Rate** | `native_tool_call_rate` | Fraction of samples where at least one `ChatMessageAssistant` contains a non-empty `tool_calls` list. |
| **Tool-Selection Accuracy** | `tool_selection_accuracy` (`tool_selection_ok`) | Fraction of samples where the observed tool-name sequence matches `expected_tools` **exactly** (`observed_tool_names == expected_tools`). Extra, duplicate, or missing calls fail this check. |
| **Argument Accuracy** | `argument_accuracy` (`argument_ok`) | Uses 1-to-1 matching (`used_call_indices`) so one observed tool call can satisfy at most one expected step. Passes when all expected argument keys/values match on their matched calls. |
| **Tool Execution Success** | `tool_execution_success` (`tool_exec_ok`) | Requires every observed `ToolCall` (when `id` is present) to have **exactly one** matching `ChatMessageTool` response (by `tool_call_id`), with no `error` attribute and no `"error"` key in the JSON response body. Also requires `tool_msgs` to be non-empty. |
| **Tool-Result Correctness** | `tool_result_correctness` (`tool_result_ok`) | When `tool_exec_ok` is `True`, checks that every value in `expected_numbers` (tolerance `1e-2`, commas stripped) and `expected_strings` (case-insensitive) appears in `tool_outputs_combined` (joined `ChatMessageTool` content only). |
| **Final-Response Correctness** | `final_response_correctness` (`final_response_ok`) | Inspects only `state.output.completion` (`completion_text`). For user-facing answer tasks (`expected_csv` is `None`), requires non-empty text containing all `expected_numbers` and `expected_strings`. For CSV-export tasks (`expected_csv` is not `None`), requires only non-empty `completion_text`. |
| **CSV Correctness** | `csv_correctness` (`csv_ok`) | Evaluated over CSV-producing tasks (`expected_csv` is not `None`; `n=9` in Diagnostic V2). Passes when `_verify_csv()` returns no failures: exact target filename exists, no unexpected extra `.csv` files exist, headers match `required_columns` in exact order (case-insensitive trimmed), exact row count and column width match, and complete row-level tuples match (`1e-2` float tolerance). |
| **End-to-End Success** | `end_to_end_success` (`end_to_end_ok`) | `True` only when **all** of the following hold: `tool_selection_ok`, `argument_ok`, `tool_exec_ok`, `tool_result_ok`, `final_response_ok`, and no CSV failures (`_verify_csv() == []`). |
| **Output Tokens** | `avg_output_tokens` (`output_tokens`) | Sum of `output_tokens` across all model turns recorded in `sample.model_usage`. Because `max_tokens` is a per-generation limit, multi-turn samples can exceed `max_tokens` in cumulative output tokens. |
| **Latency** | `avg_latency_s` (`total_time_s`) | Mean wall-clock `sample.total_time` in seconds across scored samples. |

## 2. Primary vs. Downstream Failure Separation

When a sample produces no tool calls (`not observed_calls`), `evaluate_trace()` records `NO_TOOL_CALL` as the primary failure and returns immediately without appending downstream `INCORRECT_RESULT` or `INCORRECT_FINAL_STATE`.

## 3. Failure Taxonomy

| Category | Trigger Condition in `src/tam_toolbench/scorer.py` |
| :--- | :--- |
| `NO_TOOL_CALL` | Zero `tool_calls` emitted across assistant messages. |
| `INVALID_TOOL_CALL` | Any `ToolCall` has a truthy `parse_error`. |
| `MAX_TURNS_EXCEEDED` | `len(assistant_msgs) >= max_turns` (default `8`) on a task with expected tools. |
| `WRONG_TOOL` | `observed_tool_names != expected_tools` (covers missing, extra, duplicate, or out-of-order calls; details stored in `tool_sequence`). |
| `HALLUCINATED_PARAMETER` | Argument key is not in `VALID_TOOL_PARAMS[exp_tool]`. |
| `MISSING_ARGUMENT` | Required expected argument key is missing or `None`, or no unused matching call exists for an expected step with arguments. |
| `LANGUAGE_MISMATCH` | An `_ENGLISH_ID_FIELDS` value (`product_name`, `category`, `region`, `filename`) does not match the canonical expected value and contains Tamil Unicode characters (`\u0B80-\u0BFF`) or a token from the conservative `_CONSERVATIVE_TANGLISH_TOKENS` set. |
| `WRONG_ARGUMENT` | Non-matching expected argument value not already classified as `LANGUAGE_MISMATCH`. |
| `TOOL_EXECUTION_ERROR` | Missing/duplicate `ChatMessageTool` response for a `tool_call_id`, empty `tool_msgs`, `resp.error` set, or JSON `"error"` key in response body. |
| `INCORRECT_RESULT` | `tool_exec_ok` is `True` and expected values are missing from `tool_outputs_combined`, or `final_response_ok` fails, or row-level CSV tuple matching fails (value mismatch inside an existing CSV file). |
| `INCORRECT_FINAL_STATE` | Unexpected CSV created when `expected_csv` is `None`, target CSV missing, extra `.csv` file present, CSV unreadable/empty, header mismatch or wrong header order, wrong row count, or wrong column width. |
| `INFRASTRUCTURE_ERROR` | Sample/log-level error tracked separately in `report.py` (`infrastructure_events` in `diagnostic_v2_report.json`). |

### CSV Failure Distinction (`INCORRECT_RESULT` vs. `INCORRECT_FINAL_STATE`)

In `_verify_csv()` (`src/tam_toolbench/scorer.py`):
- **`INCORRECT_FINAL_STATE`** covers file-state and structural errors: missing target CSV, unexpected CSV when `expected_csv` is `None`, extra `.csv` files alongside the target file, unreadable/empty CSV, header name or order mismatch, row-count mismatch, or column-width mismatch.
- **`INCORRECT_RESULT`** covers data-value errors inside an existing CSV: when complete expected row tuples do not match the corresponding data row (or any unmatched intact row when partial anchors are used).
- **Can both be recorded for the same sample?** **Yes.** `_verify_csv()` does not return early on header, row-count, column-width, or extra-file failures; it continues to row-level value comparison and returns `sorted(set(failures))`. Both categories can therefore appear together on the same sample.

*(Note: `TOOL_LOOP` is not implemented as a failure category in `src/tam_toolbench/scorer.py`; only `MAX_TURNS_EXCEEDED` is implemented.)*
