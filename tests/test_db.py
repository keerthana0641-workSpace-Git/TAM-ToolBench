"""Unit tests for synthetic SQLite sales database."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from tam_toolbench.db import (
    SYNTHETIC_RECORDS,
    init_sales_db,
    verify_sales_db_row_count,
)


def test_init_sales_db_creates_expected_records(tmp_path: Path) -> None:
    db_path = tmp_path / "sales.db"
    init_sales_db(db_path)
    assert db_path.exists()
    assert verify_sales_db_row_count(db_path) == len(SYNTHETIC_RECORDS)


def test_init_sales_db_overwrite_false_does_not_duplicate(tmp_path: Path) -> None:
    db_path = init_sales_db(tmp_path / "sales.db", overwrite=True)
    # Repeated call with overwrite=False must not append duplicate rows.
    init_sales_db(db_path, overwrite=False)
    assert verify_sales_db_row_count(db_path) == 20


def test_verify_sales_db_row_count_detects_mismatch(tmp_path: Path) -> None:
    db_path = init_sales_db(tmp_path / "sales.db", overwrite=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("DELETE FROM sales WHERE sale_id = 1")
        conn.commit()
    finally:
        conn.close()

    with pytest.raises(AssertionError):
        verify_sales_db_row_count(db_path)
