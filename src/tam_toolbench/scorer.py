"""Deterministic ground-truth scorer and failure taxonomy for TAM-ToolBench."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from inspect_ai.model import ChatMessageAssistant, ChatMessageTool
from inspect_ai.scorer import Score, Target, accuracy, scorer
from inspect_ai.solver import TaskState

VALID_TOOL_PARAMS: dict[str, set[str]] = {
    "query_sales": {
        "start_date",
        "end_date",
        "product_name",
        "category",
        "region",
        "group_by",
        "sort_by",
        "sort_order",
        "limit",
    },
    "calculator": {"expression", "round_digits"},
    "export_csv": {"filename", "headers", "rows"},
}

_TAMIL_CHAR_RE = re.compile(r"[\u0B80-\u0BFF]")
_ENGLISH_ID_FIELDS = {"product_name", "category", "region", "filename"}
_CONSERVATIVE_TANGLISH_TOKENS = {
    "porul",
    "maasam",
    "masam",
    "athigam",
    "adhigam",
    "vendam",
    "pannu",
    "edhu",
    "kanakku",
    "varum",
    "irunthu",
    "kudutha",
    "oor",
    "enna",
    "evlo",
}


def _contains_tamil_script(value: str) -> bool:
    return bool(_TAMIL_CHAR_RE.search(value))


def _is_language_mismatch(obs_val: str, exp_val: Any) -> bool:
    """Conservatively detect Tamil script or unambiguous Tanglish in English ID fields."""
    if obs_val.strip().lower() == str(exp_val).strip().lower():
        return False
    if _contains_tamil_script(obs_val):
        return True
    tokens = set(re.findall(r"[a-z]+", obs_val.lower()))
    return bool(tokens & _CONSERVATIVE_TANGLISH_TOKENS)


def _normalize_text_for_number_search(text: str) -> str:
    return text.replace(",", "")


def _number_present(num: float, text: str, tol: float = 1e-2) -> bool:
    cleaned = _normalize_text_for_number_search(text)
    for match in re.finditer(r"-?\d+(?:\.\d+)?", cleaned):
        try:
            val = float(match.group(0))
            if abs(val - num) <= tol:
                return True
        except ValueError:
            continue
    return False


def _cell_matches(obs_cell: str, exp_val: str | int | float, tol: float = 1e-2) -> bool:
    obs_clean = obs_cell.strip()
    if isinstance(exp_val, (int, float)):
        try:
            return abs(float(obs_clean.replace(",", "")) - float(exp_val)) <= tol
        except ValueError:
            return False
    return obs_clean.lower() == str(exp_val).strip().lower()


def _row_matches(obs_row: list[str], exp_tuple: list[str | int | float]) -> bool:
    if len(obs_row) != len(exp_tuple):
        return False
    return all(_cell_matches(obs_row[i], exp_tuple[i]) for i in range(len(exp_tuple)))


def _verify_csv(output_dir: Path, expected_csv: dict[str, Any] | None) -> list[str]:
    failures: list[str] = []
    csv_files = sorted(output_dir.glob("*.csv")) if output_dir.exists() else []

    if expected_csv is None:
        if csv_files:
            failures.append("INCORRECT_FINAL_STATE")
        return failures

    target_file = output_dir / expected_csv["filename"]
    if not target_file.exists():
        failures.append("INCORRECT_FINAL_STATE")
        return failures

    # Reject unexpected extra CSV files alongside the requested output file.
    if len(csv_files) != 1 or csv_files[0].name != expected_csv["filename"]:
        failures.append("INCORRECT_FINAL_STATE")

    try:
        with target_file.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.reader(f))
    except Exception:
        failures.append("INCORRECT_FINAL_STATE")
        return failures

    if not rows:
        failures.append("INCORRECT_FINAL_STATE")
        return failures

    headers = [h.strip().lower() for h in rows[0]]
    expected_headers = [c.strip().lower() for c in expected_csv["required_columns"]]
    data_rows = rows[1:]

    # Exact header names and exact order.
    if headers != expected_headers:
        failures.append("INCORRECT_FINAL_STATE")

    if len(data_rows) != expected_csv["expected_row_count"]:
        failures.append("INCORRECT_FINAL_STATE")

    width = len(expected_headers)
    if any(len(r) != width for r in data_rows):
        failures.append("INCORRECT_FINAL_STATE")

    exp_vals = expected_csv.get("expected_values", [])
    if width > 0 and exp_vals and len(exp_vals) % width == 0:
        exp_tuples = [exp_vals[i : i + width] for i in range(0, len(exp_vals), width)]
        if len(exp_tuples) == len(data_rows):
            for idx, exp_tuple in enumerate(exp_tuples):
                if not _row_matches(data_rows[idx], exp_tuple):
                    failures.append("INCORRECT_RESULT")
                    break
        else:
            used_rows: set[int] = set()
            for exp_tuple in exp_tuples:
                matched_idx = next(
                    (
                        r_idx
                        for r_idx, r in enumerate(data_rows)
                        if r_idx not in used_rows and _row_matches(r, exp_tuple)
                    ),
                    None,
                )
                if matched_idx is None:
                    failures.append("INCORRECT_RESULT")
                    break
                used_rows.add(matched_idx)

    return sorted(set(failures))


def _analyze_tool_sequence(expected_tools: list[str], observed_tools: list[str]) -> dict[str, Any]:
    exp_counts = Counter(expected_tools)
    obs_counts = Counter(observed_tools)
    missing = [t for t, c in exp_counts.items() for _ in range(max(0, c - obs_counts[t]))]
    extra = [t for t, c in obs_counts.items() for _ in range(max(0, c - exp_counts[t]))]
    duplicates = [t for t, c in obs_counts.items() if c > exp_counts[t] and exp_counts[t] > 0]
    return {
        "exact_match": observed_tools == expected_tools,
        "missing_tools": missing,
        "extra_tools": extra,
        "duplicate_tools": duplicates,
    }


def evaluate_trace(
    messages: list[Any],
    completion_text: str,
    metadata: dict[str, Any],
    output_dir: Path,
    max_turns: int = 8,
) -> dict[str, Any]:
    """Deterministically evaluate a single sample's message trace and CSV state."""
    failures: list[str] = []
    expected_tools: list[str] = metadata.get("expected_tools", [])
    expected_args_list: list[dict[str, Any]] = metadata.get("expected_arguments", [])
    expected_numbers: list[float] = metadata.get("expected_numbers", [])
    expected_strings: list[str] = metadata.get("expected_strings", [])
    expected_csv: dict[str, Any] | None = metadata.get("expected_csv")

    assistant_msgs = [m for m in messages if isinstance(m, ChatMessageAssistant)]
    tool_msgs = [m for m in messages if isinstance(m, ChatMessageTool)]

    observed_calls: list[dict[str, Any]] = []
    for msg in assistant_msgs:
        for tc in getattr(msg, "tool_calls", None) or []:
            if getattr(tc, "parse_error", None):
                failures.append("INVALID_TOOL_CALL")
            observed_calls.append(
                {
                    "id": getattr(tc, "id", None),
                    "function": tc.function,
                    "arguments": tc.arguments or {},
                }
            )

    observed_tool_names = [c["function"] for c in observed_calls]

    if len(assistant_msgs) >= max_turns and expected_tools:
        failures.append("MAX_TURNS_EXCEEDED")

    # Primary failure: NO_TOOL_CALL. Do not overcount downstream INCORRECT_RESULT.
    if not observed_calls:
        failures.append("NO_TOOL_CALL")
        return {
            "tool_selection_ok": False,
            "argument_ok": False,
            "tool_exec_ok": False,
            "tool_result_ok": False,
            "final_response_ok": False,
            "end_to_end_ok": False,
            "failures": sorted(set(failures)),
            "observed_tools": observed_tool_names,
            "tool_sequence": _analyze_tool_sequence(expected_tools, observed_tool_names),
        }

    # Exact expected tool sequence verification.
    seq_info = _analyze_tool_sequence(expected_tools, observed_tool_names)
    tool_selection_ok = seq_info["exact_match"]
    if not tool_selection_ok:
        failures.append("WRONG_TOOL")

    # 1-to-1 argument matching (each observed call can satisfy at most one expected step).
    arg_checks_total = 0
    arg_checks_passed = 0
    used_call_indices: set[int] = set()
    for idx, exp_tool in enumerate(expected_tools):
        exp_args = expected_args_list[idx] if idx < len(expected_args_list) else {}
        candidate_indices = [
            c_idx
            for c_idx, c in enumerate(observed_calls)
            if c_idx not in used_call_indices and c["function"] == exp_tool
        ]
        if not candidate_indices:
            if exp_args:
                arg_checks_total += len(exp_args)
                failures.append("MISSING_ARGUMENT")
            continue

        best_idx = candidate_indices[0]
        best_passed = -1
        best_failures: list[str] = []
        for c_idx in candidate_indices:
            call_failures: list[str] = []
            args = observed_calls[c_idx]["arguments"]
            valid_keys = VALID_TOOL_PARAMS.get(exp_tool, set())
            for k in args:
                if k not in valid_keys:
                    call_failures.append("HALLUCINATED_PARAMETER")

            passed = 0
            for k, exp_val in exp_args.items():
                if k not in args or args[k] is None:
                    call_failures.append("MISSING_ARGUMENT")
                    continue
                obs_val = args[k]
                if isinstance(obs_val, str) and k in _ENGLISH_ID_FIELDS:
                    if _is_language_mismatch(obs_val, exp_val):
                        call_failures.append("LANGUAGE_MISMATCH")
                        continue
                    if obs_val.strip().lower() != str(exp_val).strip().lower():
                        call_failures.append("WRONG_ARGUMENT")
                        continue
                elif obs_val != exp_val:
                    call_failures.append("WRONG_ARGUMENT")
                    continue
                passed += 1

            if passed > best_passed:
                best_passed = passed
                best_failures = call_failures
                best_idx = c_idx

        used_call_indices.add(best_idx)
        arg_checks_total += len(exp_args)
        arg_checks_passed += max(best_passed, 0)
        failures.extend(best_failures)

    argument_ok = arg_checks_total == 0 or (arg_checks_passed == arg_checks_total)

    # 1-to-1 tool call -> successful tool response verification.
    tool_msgs_by_id: dict[str, list[ChatMessageTool]] = defaultdict(list)
    tool_outputs_text: list[str] = []
    for tmsg in tool_msgs:
        content_str = tmsg.content if isinstance(tmsg.content, str) else str(tmsg.content)
        tool_outputs_text.append(content_str)
        tc_id = getattr(tmsg, "tool_call_id", None)
        if tc_id is not None:
            tool_msgs_by_id[str(tc_id)].append(tmsg)

    tool_exec_ok = True
    for call in observed_calls:
        tc_id = call.get("id")
        if tc_id is None:
            # Fallback if synthetic test omitted id: check positional error only.
            continue
        matched_resps = tool_msgs_by_id.get(str(tc_id), [])
        if len(matched_resps) != 1:
            tool_exec_ok = False
            failures.append("TOOL_EXECUTION_ERROR")
            continue
        resp = matched_resps[0]
        if getattr(resp, "error", None):
            tool_exec_ok = False
            failures.append("TOOL_EXECUTION_ERROR")
            continue
        content_str = resp.content if isinstance(resp.content, str) else str(resp.content)
        try:
            parsed = json.loads(content_str)
            if isinstance(parsed, dict) and "error" in parsed:
                tool_exec_ok = False
                failures.append("TOOL_EXECUTION_ERROR")
        except json.JSONDecodeError:
            pass

    if not tool_msgs:
        tool_exec_ok = False
        failures.append("TOOL_EXECUTION_ERROR")

    # 1. TOOL_RESULT_CORRECTNESS: verify expected values inside tool outputs only.
    tool_outputs_combined = "\n".join(tool_outputs_text)
    tool_result_ok = True
    if tool_exec_ok:
        for num in expected_numbers:
            if not _number_present(num, tool_outputs_combined):
                tool_result_ok = False
                failures.append("INCORRECT_RESULT")
                break
        if tool_result_ok:
            for s in expected_strings:
                if s.lower() not in tool_outputs_combined.lower():
                    tool_result_ok = False
                    failures.append("INCORRECT_RESULT")
                    break
    else:
        tool_result_ok = False

    # 2. FINAL_RESPONSE_CORRECTNESS: verify final assistant response separately.
    final_response_ok = bool(completion_text.strip())
    if expected_csv is None:
        if final_response_ok:
            for num in expected_numbers:
                if not _number_present(num, completion_text):
                    final_response_ok = False
                    break
        if final_response_ok:
            for s in expected_strings:
                if s.lower() not in completion_text.lower():
                    final_response_ok = False
                    break
        if not final_response_ok and tool_exec_ok:
            failures.append("INCORRECT_RESULT")
    elif not final_response_ok and tool_exec_ok:
        failures.append("INCORRECT_RESULT")

    csv_failures = _verify_csv(output_dir, expected_csv)
    failures.extend(csv_failures)

    end_to_end_ok = (
        tool_selection_ok
        and argument_ok
        and tool_exec_ok
        and tool_result_ok
        and final_response_ok
        and not csv_failures
    )

    return {
        "tool_selection_ok": tool_selection_ok,
        "argument_ok": argument_ok,
        "tool_exec_ok": tool_exec_ok,
        "tool_result_ok": tool_result_ok,
        "final_response_ok": final_response_ok,
        "end_to_end_ok": end_to_end_ok,
        "failures": sorted(set(failures)),
        "observed_tools": observed_tool_names,
        "tool_sequence": seq_info,
    }


@scorer(metrics=[accuracy()])
def tam_toolbench_scorer(output_root: Path, max_turns: int = 8):
    """Inspect AI scorer wrapping deterministic trace and CSV verification."""

    async def score(state: TaskState, target: Target) -> Score:
        sample_id = str(state.sample_id or state.metadata.get("scenario_id", "default"))
        sample_output_dir = output_root / sample_id
        completion_text = state.output.completion if state.output else ""

        result = evaluate_trace(
            messages=state.messages,
            completion_text=completion_text,
            metadata=state.metadata,
            output_dir=sample_output_dir,
            max_turns=max_turns,
        )

        return Score(
            value=1.0 if result["end_to_end_ok"] else 0.0,
            answer=completion_text[:300],
            explanation=", ".join(result["failures"]) if result["failures"] else "PASS",
            metadata=result,
        )

    return score
