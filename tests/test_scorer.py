"""Unit tests for deterministic scorer, trace checks, and CSV verification."""

from __future__ import annotations

import json
from pathlib import Path

from inspect_ai.model import ChatMessageAssistant, ChatMessageTool
from inspect_ai.tool import ToolCall

from tam_toolbench.scorer import evaluate_trace


def _base_metadata(with_csv: bool = True) -> dict:
    return {
        "expected_tools": ["query_sales", "export_csv"] if with_csv else ["query_sales"],
        "expected_arguments": [
            {"start_date": "2026-11-01", "end_date": "2026-11-30", "group_by": "product"},
            {"filename": "top.csv"},
        ]
        if with_csv
        else [{"start_date": "2026-11-01", "end_date": "2026-11-30"}],
        "expected_numbers": [47500.0],
        "expected_strings": ["Filter Coffee Powder"],
        "expected_csv": (
            {
                "filename": "top.csv",
                "required_columns": ["product_name", "total_revenue"],
                "expected_row_count": 1,
                "expected_values": ["Filter Coffee Powder", 47500.0],
            }
            if with_csv
            else None
        ),
    }


def _valid_two_step_messages() -> list:
    return [
        ChatMessageAssistant(
            content="",
            tool_calls=[
                ToolCall(
                    id="1",
                    function="query_sales",
                    arguments={"start_date": "2026-11-01", "end_date": "2026-11-30", "group_by": "product"},
                )
            ],
        ),
        ChatMessageTool(
            content=json.dumps({"rows": [{"product_name": "Filter Coffee Powder", "total_revenue": 47500.0}]}),
            tool_call_id="1",
            function="query_sales",
        ),
        ChatMessageAssistant(
            content="",
            tool_calls=[
                ToolCall(
                    id="2",
                    function="export_csv",
                    arguments={
                        "filename": "top.csv",
                        "headers": ["product_name", "total_revenue"],
                        "rows": [["Filter Coffee Powder", 47500.0]],
                    },
                )
            ],
        ),
        ChatMessageTool(
            content=json.dumps({"status": "exported"}),
            tool_call_id="2",
            function="export_csv",
        ),
    ]


def test_evaluate_trace_pass_with_csv(tmp_path: Path) -> None:
    (tmp_path / "top.csv").write_text(
        "product_name,total_revenue\nFilter Coffee Powder,47500.0\n",
        encoding="utf-8",
    )
    res = evaluate_trace(_valid_two_step_messages(), "Done: Filter Coffee Powder 47500.0", _base_metadata(True), tmp_path)
    assert res["end_to_end_ok"] is True
    assert res["failures"] == []


def test_no_tool_call_does_not_overcount_incorrect_result(tmp_path: Path) -> None:
    res = evaluate_trace([], "I cannot do that.", _base_metadata(False), tmp_path)
    assert res["end_to_end_ok"] is False
    assert res["failures"] == ["NO_TOOL_CALL"]


def test_detects_language_mismatch(tmp_path: Path) -> None:
    messages = [
        ChatMessageAssistant(
            content="",
            tool_calls=[
                ToolCall(
                    id="1",
                    function="query_sales",
                    arguments={"start_date": "2026-11-01", "end_date": "2026-11-30", "region": "சென்னை"},
                )
            ],
        ),
        ChatMessageTool(content=json.dumps({"rows": []}), tool_call_id="1", function="query_sales"),
    ]
    meta = {
        "expected_tools": ["query_sales"],
        "expected_arguments": [{"start_date": "2026-11-01", "end_date": "2026-11-30", "region": "Chennai"}],
        "expected_numbers": [47500.0],
        "expected_strings": ["Filter Coffee Powder"],
        "expected_csv": None,
    }
    res = evaluate_trace(messages, "", meta, tmp_path)
    assert "LANGUAGE_MISMATCH" in res["failures"]
    assert res["end_to_end_ok"] is False


def test_rejects_duplicate_tool_call_and_missing_tool_response(tmp_path: Path) -> None:
    (tmp_path / "top.csv").write_text(
        "product_name,total_revenue\nFilter Coffee Powder,47500.0\n",
        encoding="utf-8",
    )
    msgs = _valid_two_step_messages()
    # Add an extra duplicate query_sales call without a response
    msgs.append(
        ChatMessageAssistant(
            content="",
            tool_calls=[ToolCall(id="3", function="query_sales", arguments={"limit": 1})],
        )
    )
    res = evaluate_trace(msgs, "Done", _base_metadata(True), tmp_path)
    assert res["tool_selection_ok"] is False
    assert "WRONG_TOOL" in res["failures"]
    assert res["tool_exec_ok"] is False
    assert "TOOL_EXECUTION_ERROR" in res["failures"]


def test_one_to_one_argument_matching_for_repeated_tools(tmp_path: Path) -> None:
    msgs = [
        ChatMessageAssistant(
            content="",
            tool_calls=[
                ToolCall(id="1", function="query_sales", arguments={"start_date": "2026-10-01"}),
                ToolCall(id="2", function="query_sales", arguments={"start_date": "2026-10-01"}),
            ],
        ),
        ChatMessageTool(content=json.dumps({"rows": [{"revenue": 25000.0}]}), tool_call_id="1", function="query_sales"),
        ChatMessageTool(content=json.dumps({"rows": [{"revenue": 25000.0}]}), tool_call_id="2", function="query_sales"),
    ]
    meta = {
        "expected_tools": ["query_sales", "query_sales"],
        "expected_arguments": [{"start_date": "2026-10-01"}, {"start_date": "2026-11-01"}],
        "expected_numbers": [25000.0],
        "expected_strings": [],
        "expected_csv": None,
    }
    res = evaluate_trace(msgs, "25000.0", meta, tmp_path)
    assert res["argument_ok"] is False
    assert "WRONG_ARGUMENT" in res["failures"]


def test_csv_rejects_wrong_header_order_swapped_rows_and_extra_files(tmp_path: Path) -> None:
    # 1. Wrong header order
    (tmp_path / "top.csv").write_text(
        "total_revenue,product_name\n47500.0,Filter Coffee Powder\n",
        encoding="utf-8",
    )
    res_hdr = evaluate_trace(_valid_two_step_messages(), "Filter Coffee Powder 47500.0", _base_metadata(True), tmp_path)
    assert "INCORRECT_FINAL_STATE" in res_hdr["failures"]

    # 2. Extra unexpected CSV file alongside target
    (tmp_path / "top.csv").write_text(
        "product_name,total_revenue\nFilter Coffee Powder,47500.0\n",
        encoding="utf-8",
    )
    (tmp_path / "extra.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    res_extra = evaluate_trace(_valid_two_step_messages(), "Filter Coffee Powder 47500.0", _base_metadata(True), tmp_path)
    assert "INCORRECT_FINAL_STATE" in res_extra["failures"]
    (tmp_path / "extra.csv").unlink()

    # 3. Values swapped across unrelated rows in a 2-row CSV
    meta_2row = {
        "expected_tools": ["query_sales", "export_csv"],
        "expected_arguments": [{"group_by": "product"}, {"filename": "two.csv"}],
        "expected_numbers": [47500.0],
        "expected_strings": ["Filter Coffee Powder"],
        "expected_csv": {
            "filename": "two.csv",
            "required_columns": ["product_name", "total_revenue"],
            "expected_row_count": 2,
            "expected_values": ["Filter Coffee Powder", 47500.0, "Masala Tea Pack", 17100.0],
        },
    }
    (tmp_path / "top.csv").unlink()
    (tmp_path / "two.csv").write_text(
        "product_name,total_revenue\nFilter Coffee Powder,17100.0\nMasala Tea Pack,47500.0\n",
        encoding="utf-8",
    )
    res_swap = evaluate_trace(_valid_two_step_messages(), "Filter Coffee Powder 47500.0", meta_2row, tmp_path)
    assert "INCORRECT_RESULT" in res_swap["failures"]
    assert res_swap["end_to_end_ok"] is False


def test_tool_result_vs_final_response_separation(tmp_path: Path) -> None:
    meta = _base_metadata(with_csv=False)
    valid_msgs = [
        ChatMessageAssistant(
            content="",
            tool_calls=[
                ToolCall(
                    id="1",
                    function="query_sales",
                    arguments={"start_date": "2026-11-01", "end_date": "2026-11-30"},
                )
            ],
        ),
        ChatMessageTool(
            content=json.dumps({"rows": [{"product_name": "Filter Coffee Powder", "total_revenue": 47500.0}]}),
            tool_call_id="1",
            function="query_sales",
        ),
    ]

    # 1. Correct tool result + correct final response
    res_both = evaluate_trace(valid_msgs, "Filter Coffee Powder had 47500.0 revenue.", meta, tmp_path)
    assert res_both["tool_result_ok"] is True
    assert res_both["final_response_ok"] is True
    assert res_both["end_to_end_ok"] is True

    # 2. Correct tool result + missing final answer
    res_missing = evaluate_trace(valid_msgs, "", meta, tmp_path)
    assert res_missing["tool_result_ok"] is True
    assert res_missing["final_response_ok"] is False
    assert res_missing["end_to_end_ok"] is False
    assert "INCORRECT_RESULT" in res_missing["failures"]

    # 3. Correct tool result + incorrect final answer
    res_wrong_final = evaluate_trace(valid_msgs, "Masala Tea Pack had 12000.0 revenue.", meta, tmp_path)
    assert res_wrong_final["tool_result_ok"] is True
    assert res_wrong_final["final_response_ok"] is False
    assert res_wrong_final["end_to_end_ok"] is False
    assert "INCORRECT_RESULT" in res_wrong_final["failures"]

    # 4. Incorrect tool result + correct-looking final answer
    bad_tool_msgs = [
        valid_msgs[0],
        ChatMessageTool(
            content=json.dumps({"rows": [{"product_name": "Masala Tea Pack", "total_revenue": 12000.0}]}),
            tool_call_id="1",
            function="query_sales",
        ),
    ]
    res_bad_tool = evaluate_trace(bad_tool_msgs, "Filter Coffee Powder had 47500.0 revenue.", meta, tmp_path)
    assert res_bad_tool["tool_result_ok"] is False
    assert res_bad_tool["final_response_ok"] is True
    assert res_bad_tool["end_to_end_ok"] is False
    assert "INCORRECT_RESULT" in res_bad_tool["failures"]


def test_multiple_tool_calls_with_separate_outputs(tmp_path: Path) -> None:
    msgs = [
        ChatMessageAssistant(
            content="",
            tool_calls=[
                ToolCall(id="1", function="query_sales", arguments={"product_name": "Filter Coffee Powder"}),
            ],
        ),
        ChatMessageTool(
            content=json.dumps({"rows": [{"product_name": "Filter Coffee Powder", "total_revenue": 47500.0}]}),
            tool_call_id="1",
            function="query_sales",
        ),
        ChatMessageAssistant(
            content="",
            tool_calls=[
                ToolCall(id="2", function="calculator", arguments={"expression": "47500 * 0.18"}),
            ],
        ),
        ChatMessageTool(
            content=json.dumps({"expression": "47500 * 0.18", "result": 8550.0}),
            tool_call_id="2",
            function="calculator",
        ),
    ]
    meta = {
        "expected_tools": ["query_sales", "calculator"],
        "expected_arguments": [{"product_name": "Filter Coffee Powder"}, {}],
        "expected_numbers": [47500.0, 8550.0],
        "expected_strings": ["Filter Coffee Powder"],
        "expected_csv": None,
    }
    res = evaluate_trace(msgs, "Filter Coffee Powder revenue is 47500.0 and 18% GST is 8550.0.", meta, tmp_path)
    assert res["tool_result_ok"] is True
    assert res["final_response_ok"] is True
    assert res["end_to_end_ok"] is True


def test_language_mismatch_edge_cases(tmp_path: Path) -> None:
    def _run_region_arg(arg_val: str, expected_val: str = "Madurai", field: str = "region") -> list[str]:
        msgs = [
            ChatMessageAssistant(
                content="",
                tool_calls=[ToolCall(id="1", function="query_sales", arguments={field: arg_val})],
            ),
            ChatMessageTool(
                content=json.dumps({"rows": [{"product_name": "Filter Coffee Powder", "total_revenue": 47500.0}]}),
                tool_call_id="1",
                function="query_sales",
            ),
        ]
        meta = {
            "expected_tools": ["query_sales"],
            "expected_arguments": [{field: expected_val}],
            "expected_numbers": [47500.0],
            "expected_strings": ["Filter Coffee Powder"],
            "expected_csv": None,
        }
        return evaluate_trace(msgs, "Filter Coffee Powder 47500.0", meta, tmp_path)["failures"]

    # Tamil script -> LANGUAGE_MISMATCH
    assert "LANGUAGE_MISMATCH" in _run_region_arg("மதுரை", "Madurai", "region")
    # Common Romanized Tamil -> LANGUAGE_MISMATCH
    assert "LANGUAGE_MISMATCH" in _run_region_arg("porul", "Filter Coffee Powder", "product_name")
    # Valid English identifier & product names -> no LANGUAGE_MISMATCH
    assert "LANGUAGE_MISMATCH" not in _run_region_arg("Chennai", "Chennai", "region")
    assert "LANGUAGE_MISMATCH" not in _run_region_arg("Filter Coffee Powder", "Filter Coffee Powder", "product_name")
    # Legitimate Tamil/Indian product & city names -> no LANGUAGE_MISMATCH
    assert "LANGUAGE_MISMATCH" not in _run_region_arg("Madurai", "Madurai", "region")
    assert "LANGUAGE_MISMATCH" not in _run_region_arg("Ghee 500ml", "Ghee 500ml", "product_name")
