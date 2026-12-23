"""Synthetic SQLite sales database for TAM-ToolBench."""

from __future__ import annotations

import sqlite3
from pathlib import Path

SIMULATED_TODAY = "2026-12-01"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sales (
    sale_id INTEGER PRIMARY KEY AUTOINCREMENT,
    sale_date TEXT NOT NULL,
    product_name TEXT NOT NULL,
    category TEXT NOT NULL,
    region TEXT NOT NULL,
    quantity INTEGER NOT NULL,
    unit_price REAL NOT NULL,
    discount_pct REAL NOT NULL,
    revenue REAL NOT NULL
);
"""

# Deterministic synthetic sales records spanning 2026-09 to 2026-11.
# Each tuple: (sale_date, product_name, category, region, quantity, unit_price, discount_pct)
# revenue is computed as round(quantity * unit_price * (1 - discount_pct / 100.0), 2)
SYNTHETIC_RECORDS: list[tuple[str, str, str, str, int, float, float]] = [
    # September 2026
    ("2026-09-05", "Filter Coffee Powder", "Beverages", "Chennai", 80, 250.0, 0.0),
    ("2026-09-10", "Masala Tea Pack", "Beverages", "Coimbatore", 60, 180.0, 5.0),
    ("2026-09-14", "Basmati Rice 5kg", "Grains", "Madurai", 30, 620.0, 0.0),
    ("2026-09-19", "Ghee 500ml", "Dairy", "Chennai", 40, 420.0, 0.0),
    ("2026-09-24", "Turmeric Powder", "Spices", "Trichy", 90, 120.0, 10.0),
    # October 2026
    ("2026-10-03", "Filter Coffee Powder", "Beverages", "Chennai", 100, 250.0, 0.0),
    ("2026-10-08", "Basmati Rice 5kg", "Grains", "Coimbatore", 45, 620.0, 5.0),
    ("2026-10-12", "Ghee 500ml", "Dairy", "Madurai", 50, 420.0, 0.0),
    ("2026-10-18", "Gingelly Oil 1L", "Oils", "Chennai", 55, 380.0, 0.0),
    ("2026-10-22", "Masala Tea Pack", "Beverages", "Trichy", 70, 180.0, 0.0),
    ("2026-10-27", "Cardamom 100g", "Spices", "Coimbatore", 35, 300.0, 0.0),
    # November 2026 ("last month" relative to SIMULATED_TODAY = 2026-12-01)
    ("2026-11-02", "Filter Coffee Powder", "Beverages", "Chennai", 120, 250.0, 0.0),
    ("2026-11-05", "Filter Coffee Powder", "Beverages", "Coimbatore", 70, 250.0, 0.0),
    ("2026-11-08", "Basmati Rice 5kg", "Grains", "Chennai", 50, 620.0, 0.0),
    ("2026-11-11", "Ghee 500ml", "Dairy", "Madurai", 60, 420.0, 0.0),
    ("2026-11-14", "Gingelly Oil 1L", "Oils", "Trichy", 45, 380.0, 0.0),
    ("2026-11-18", "Masala Tea Pack", "Beverages", "Chennai", 95, 180.0, 0.0),
    ("2026-11-21", "Turmeric Powder", "Spices", "Madurai", 85, 120.0, 0.0),
    ("2026-11-25", "Cardamom 100g", "Spices", "Coimbatore", 40, 300.0, 0.0),
    ("2026-11-28", "Jaggery 1kg", "Grains", "Trichy", 65, 140.0, 0.0),
]


def verify_sales_db_row_count(
    db_path: Path,
    expected_rows: int = len(SYNTHETIC_RECORDS),
) -> int:
    """Verify the SQLite sales table contains the exact expected row count."""
    if not db_path.exists():
        raise FileNotFoundError(f"Sales database not found: {db_path}")
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        count = int(conn.execute("SELECT COUNT(*) FROM sales").fetchone()[0])
    finally:
        conn.close()
    if count != expected_rows:
        raise AssertionError(
            f"Expected {expected_rows} rows in {db_path}, found {count}"
        )
    return count


def init_sales_db(db_path: Path, overwrite: bool = True) -> Path:
    """Create and populate the deterministic synthetic SQLite sales database."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        if not overwrite:
            verify_sales_db_row_count(db_path)
            return db_path
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    try:
        conn.execute(SCHEMA_SQL)
        rows = []
        for sale_date, product, category, region, qty, price, disc in SYNTHETIC_RECORDS:
            revenue = round(qty * price * (1.0 - disc / 100.0), 2)
            rows.append((sale_date, product, category, region, qty, price, disc, revenue))
        conn.executemany(
            """
            INSERT INTO sales (
                sale_date, product_name, category, region,
                quantity, unit_price, discount_pct, revenue
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
    finally:
        conn.close()
    verify_sales_db_row_count(db_path)
    return db_path
