"""Simulated Pydantic-validated tools for TAM-ToolBench."""

from __future__ import annotations

import ast
import contextvars
import csv
import json
import operator
import re
import sqlite3
from pathlib import Path
from typing import Any, Literal

from inspect_ai.tool import tool
from pydantic import BaseModel, Field, field_validator

# Per-sample isolated output directory context variable for export_csv.
current_output_dir: contextvars.ContextVar[Path] = contextvars.ContextVar(
    "current_output_dir",
    default=Path("outputs/default"),
)

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_GROUP_BY_MAP: dict[str, tuple[str, str]] = {
    "none": (
        "sale_date, product_name, category, region, quantity, unit_price, discount_pct, revenue",
        "",
    ),
    "product": (
        "product_name, SUM(quantity) AS total_quantity, ROUND(SUM(revenue), 2) AS total_revenue",
        "GROUP BY product_name",
    ),
    "category": (
        "category, SUM(quantity) AS total_quantity, ROUND(SUM(revenue), 2) AS total_revenue",
        "GROUP BY category",
    ),
    "region": (
        "region, SUM(quantity) AS total_quantity, ROUND(SUM(revenue), 2) AS total_revenue",
        "GROUP BY region",
    ),
    "month": (
        "SUBSTR(sale_date, 1, 7) AS month, SUM(quantity) AS total_quantity, ROUND(SUM(revenue), 2) AS total_revenue",
        "GROUP BY SUBSTR(sale_date, 1, 7)",
    ),
}

_SORT_BY_MAP_RAW: dict[str, str] = {
    "revenue": "revenue",
    "quantity": "quantity",
    "date": "sale_date",
    "product_name": "product_name",
}

_SORT_BY_MAP_GROUPED: dict[str, str] = {
    "revenue": "total_revenue",
    "quantity": "total_quantity",
    "date": "1",
    "product_name": "1",
}

_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


class QuerySalesArgs(BaseModel):
    start_date: str | None = None
    end_date: str | None = None
    product_name: str | None = None
    category: str | None = None
    region: str | None = None
    group_by: Literal["none", "product", "category", "region", "month"] = "none"
    sort_by: Literal["revenue", "quantity", "date", "product_name"] = "revenue"
    sort_order: Literal["asc", "desc"] = "desc"
    limit: int = Field(default=10, ge=1, le=50)

    @field_validator("start_date", "end_date")
    @classmethod
    def _validate_date(cls, value: str | None) -> str | None:
        if value is not None and not _DATE_RE.match(value):
            raise ValueError(f"Date must be YYYY-MM-DD, got: {value!r}")
        return value


class CalculatorArgs(BaseModel):
    expression: str = Field(min_length=1, max_length=200)
    round_digits: int = Field(default=2, ge=0, le=6)


class ExportCsvArgs(BaseModel):
    filename: str = Field(min_length=1, max_length=100)
    headers: list[str] = Field(min_length=1)
    rows: list[list[str | int | float]]


def _safe_eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _safe_eval_ast(node.left)
        right = _safe_eval_ast(node.right)
        if isinstance(node.op, ast.Div) and right == 0:
            raise ZeroDivisionError("Division by zero")
        return float(_BIN_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_safe_eval_ast(node.operand)))
    raise ValueError(f"Unsupported arithmetic construct: {type(node).__name__}")


def run_query_sales(db_path: Path, args: QuerySalesArgs) -> dict[str, Any]:
    """Execute a safe parameterized read-only sales query against SQLite."""
    select_cols, group_clause = _GROUP_BY_MAP[args.group_by]
    where_clauses: list[str] = []
    params: list[Any] = []

    if args.start_date is not None:
        where_clauses.append("sale_date >= ?")
        params.append(args.start_date)
    if args.end_date is not None:
        where_clauses.append("sale_date <= ?")
        params.append(args.end_date)
    if args.product_name is not None:
        where_clauses.append("LOWER(product_name) = LOWER(?)")
        params.append(args.product_name.strip())
    if args.category is not None:
        where_clauses.append("LOWER(category) = LOWER(?)")
        params.append(args.category.strip())
    if args.region is not None:
        where_clauses.append("LOWER(region) = LOWER(?)")
        params.append(args.region.strip())

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
    sort_map = _SORT_BY_MAP_RAW if args.group_by == "none" else _SORT_BY_MAP_GROUPED
    order_col = sort_map[args.sort_by]
    order_dir = "ASC" if args.sort_order == "asc" else "DESC"

    sql = (
        f"SELECT {select_cols} FROM sales {where_sql} {group_clause} "
        f"ORDER BY {order_col} {order_dir} LIMIT ?"
    )
    params.append(args.limit)

    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    try:
        cursor = conn.execute(sql, params)
        rows = [dict(row) for row in cursor.fetchall()]
    finally:
        conn.close()

    return {"rows": rows, "row_count": len(rows)}


def run_calculator(args: CalculatorArgs) -> dict[str, Any]:
    """Safely evaluate an arithmetic expression without eval()."""
    parsed = ast.parse(args.expression.strip(), mode="eval")
    value = _safe_eval_ast(parsed)
    return {
        "expression": args.expression.strip(),
        "result": round(value, args.round_digits),
    }


def sanitize_csv_filename(filename: str) -> str:
    """Restrict CSV filenames to a safe single-segment .csv name."""
    cleaned = filename.strip()
    if "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        raise ValueError(f"Invalid filename (path traversal not allowed): {filename!r}")
    if not cleaned.lower().endswith(".csv"):
        cleaned = f"{cleaned}.csv"
    if not re.match(r"^[A-Za-z0-9_.-]+$", cleaned):
        raise ValueError(f"Filename contains unsupported characters: {filename!r}")
    return cleaned


def run_export_csv(output_dir: Path, args: ExportCsvArgs) -> dict[str, Any]:
    """Write validated tabular data to a CSV inside the isolated output directory."""
    safe_name = sanitize_csv_filename(args.filename)
    for idx, row in enumerate(args.rows):
        if len(row) != len(args.headers):
            raise ValueError(
                f"Row {idx} has {len(row)} columns, expected {len(args.headers)}"
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    target_path = (output_dir / safe_name).resolve()
    if target_path.parent != output_dir.resolve():
        raise ValueError("Resolved path escaped output directory")

    with target_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(args.headers)
        writer.writerows(args.rows)

    return {
        "status": "exported",
        "filename": safe_name,
        "path": str(target_path),
        "row_count": len(args.rows),
    }


@tool
def query_sales(db_path: Path):
    async def execute(
        start_date: str | None = None,
        end_date: str | None = None,
        product_name: str | None = None,
        category: str | None = None,
        region: str | None = None,
        group_by: Literal["none", "product", "category", "region", "month"] = "none",
        sort_by: Literal["revenue", "quantity", "date", "product_name"] = "revenue",
        sort_order: Literal["asc", "desc"] = "desc",
        limit: int = 10,
    ) -> str:
        """Query synthetic sales records from the SQLite database.

        Args:
            start_date: Optional inclusive start date in YYYY-MM-DD format.
            end_date: Optional inclusive end date in YYYY-MM-DD format.
            product_name: Optional English product name filter (e.g., "Filter Coffee Powder").
            category: Optional English category filter (e.g., "Beverages", "Spices", "Dairy", "Grains", "Oils").
            region: Optional English region filter ("Chennai", "Coimbatore", "Madurai", "Trichy").
            group_by: Aggregation level: "none", "product", "category", "region", or "month".
            sort_by: Sort field: "revenue", "quantity", "date", or "product_name".
            sort_order: Sort direction: "desc" or "asc".
            limit: Maximum number of rows to return (1 to 50).
        """
        try:
            args = QuerySalesArgs(
                start_date=start_date,
                end_date=end_date,
                product_name=product_name,
                category=category,
                region=region,
                group_by=group_by,
                sort_by=sort_by,
                sort_order=sort_order,
                limit=limit,
            )
            return json.dumps(run_query_sales(db_path, args))
        except Exception as exc:
            return json.dumps({"error": str(exc)})

    return execute


@tool
def calculator():
    async def execute(expression: str, round_digits: int = 2) -> str:
        """Evaluate a safe arithmetic expression using +, -, *, / and parentheses.

        Args:
            expression: Arithmetic expression (e.g., "(47500 - 31000) / 31000 * 100").
            round_digits: Number of decimal places to round the result (0 to 6).
        """
        try:
            args = CalculatorArgs(expression=expression, round_digits=round_digits)
            return json.dumps(run_calculator(args))
        except Exception as exc:
            return json.dumps({"error": str(exc)})

    return execute


@tool
def export_csv():
    async def execute(
        filename: str,
        headers: list[str],
        rows: list[list[str | int | float]],
    ) -> str:
        """Export verified results to a CSV file in the designated output directory.

        Args:
            filename: Output CSV filename (e.g., "top_product.csv").
            headers: List of column header names.
            rows: List of data rows matching the header length.
        """
        try:
            args = ExportCsvArgs(filename=filename, headers=headers, rows=rows)
            return json.dumps(run_export_csv(current_output_dir.get(), args))
        except Exception as exc:
            return json.dumps({"error": str(exc)})

    return execute
