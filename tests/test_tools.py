"""Unit tests for query_sales, calculator, and export_csv."""

from __future__ import annotations

from pathlib import Path

import pytest

from tam_toolbench.db import init_sales_db
from tam_toolbench.tools import (
    CalculatorArgs,
    ExportCsvArgs,
    QuerySalesArgs,
    run_calculator,
    run_export_csv,
    run_query_sales,
)


def test_query_sales_top_november_product(tmp_path: Path) -> None:
    db_path = init_sales_db(tmp_path / "sales.db")
    res = run_query_sales(
        db_path,
        QuerySalesArgs(
            start_date="2026-11-01",
            end_date="2026-11-30",
            group_by="product",
            sort_by="revenue",
            sort_order="desc",
            limit=1,
        ),
    )
    assert res["row_count"] == 1
    assert res["rows"][0]["product_name"] == "Filter Coffee Powder"
    assert res["rows"][0]["total_revenue"] == 47500.0


def test_calculator_safe_eval_and_guards() -> None:
    res = run_calculator(CalculatorArgs(expression="(47500 - 25000) / 25000 * 100"))
    assert res["result"] == 90.0

    with pytest.raises(ZeroDivisionError):
        run_calculator(CalculatorArgs(expression="10 / 0"))

    with pytest.raises(ValueError):
        run_calculator(CalculatorArgs(expression="__import__('os').system('echo hi')"))


def test_export_csv_and_path_traversal_guard(tmp_path: Path) -> None:
    out_dir = tmp_path / "outputs"
    res = run_export_csv(
        out_dir,
        ExportCsvArgs(
            filename="report.csv",
            headers=["product_name", "total_revenue"],
            rows=[["Filter Coffee Powder", 47500.0]],
        ),
    )
    assert res["status"] == "exported"
    assert (out_dir / "report.csv").exists()

    with pytest.raises(ValueError):
        run_export_csv(
            out_dir,
            ExportCsvArgs(
                filename="../escape.csv",
                headers=["a"],
                rows=[[1]],
            ),
        )
