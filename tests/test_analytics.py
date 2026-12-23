"""Unit tests for DuckDB basket distribution, top-item, and co-occurrence analytics."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import duckdb
import polars as pl
import pytest

from mining.analytics import (
    compute_basket_size_distribution,
    compute_item_cooccurrence,
    compute_top_items,
)


def _write_clean_fixture(path: Path, rows: list[dict[str, object]]) -> None:
    """Write a deterministic clean_transactions Parquet fixture via Polars.

    Time complexity: O(N). Space complexity: O(N).
    """
    schema = {
        "invoice_no": pl.Utf8,
        "stock_code": pl.Utf8,
        "description": pl.Utf8,
        "quantity": pl.Int64,
        "invoice_date": pl.Datetime("us"),
        "unit_price": pl.Float64,
        "customer_id": pl.Int64,
        "country": pl.Utf8,
        "line_total": pl.Float64,
        "dataset_source": pl.Utf8,
    }
    pl.DataFrame(rows, schema=schema).write_parquet(path, compression="snappy")


def _basket_rows() -> list[dict[str, object]]:
    """Create deterministic basket rows for analytics assertions.

    Time complexity: O(N). Space complexity: O(N).
    """
    ts = datetime(2025, 2, 1, 10, 0, 0)
    baskets = [
        ("INV-1", "A", "Item A", 1, 10.0, 1001),
        ("INV-1", "B", "Item B", 1, 20.0, 1001),
        ("INV-2", "A", "Item A", 1, 10.0, 1002),
        ("INV-2", "B", "Item B", 1, 20.0, 1002),
        ("INV-3", "A", "Item A", 1, 10.0, 1003),
        ("INV-3", "C", "Item C", 1, 5.0, 1003),
        ("INV-4", "A", "Item A", 1, 10.0, 1004),
        ("INV-4", "B", "Item B", 1, 20.0, 1004),
        ("INV-4", "C", "Item C", 1, 5.0, 1004),
    ]
    return [
        {
            "invoice_no": inv,
            "stock_code": code,
            "description": desc,
            "quantity": qty,
            "invoice_date": ts,
            "unit_price": price,
            "customer_id": customer_id,
            "country": "United Kingdom",
            "line_total": qty * price,
            "dataset_source": "synthetic",
        }
        for inv, code, desc, qty, price, customer_id in baskets
    ]


def test_top_items_and_basket_distribution(tmp_path: Path) -> None:
    """Verify top-item revenue/units/penetration and basket-size math.

    Time complexity: O(N). Space complexity: O(N).
    """
    clean_pq = tmp_path / "clean.parquet"
    top_pq = tmp_path / "top.parquet"
    dist_pq = tmp_path / "dist.parquet"
    _write_clean_fixture(clean_pq, _basket_rows())

    top_stats = compute_top_items(clean_pq, top_pq, limit=2)
    assert top_stats["top_item_count"] == 2
    assert top_stats["top_item_units"] == 7

    with duckdb.connect(":memory:") as conn:
        rows = conn.execute(
            f"""
            SELECT description, total_units, total_revenue, basket_count, basket_penetration
            FROM read_parquet('{top_pq.as_posix()}')
            ORDER BY total_revenue DESC
            """
        ).fetchall()

    assert rows[0][0] == "Item B"
    assert rows[0][1] == 3
    assert rows[0][2] == pytest.approx(60.0, abs=0.01)
    assert rows[0][3] == 3
    assert rows[0][4] == pytest.approx(0.75, abs=1e-6)
    assert rows[1][0] == "Item A"
    assert rows[1][2] == pytest.approx(40.0, abs=0.01)
    assert rows[1][4] == pytest.approx(1.0, abs=1e-6)

    dist_stats = compute_basket_size_distribution(clean_pq, dist_pq)
    assert dist_stats["basket_bucket_count"] == 2
    assert dist_stats["distribution_invoice_count"] == 4

    with duckdb.connect(":memory:") as conn:
        dist_rows = conn.execute(
            f"""
            SELECT basket_size, invoice_count, invoice_share, avg_basket_value
            FROM read_parquet('{dist_pq.as_posix()}')
            ORDER BY basket_size
            """
        ).fetchall()

    assert dist_rows[0][0] == 2
    assert dist_rows[0][1] == 3
    assert dist_rows[0][2] == pytest.approx(0.75, abs=1e-6)
    assert dist_rows[0][3] == pytest.approx(25.0, abs=0.01)
    assert dist_rows[1][0] == 3
    assert dist_rows[1][1] == 1
    assert dist_rows[1][2] == pytest.approx(0.25, abs=1e-6)
    assert dist_rows[1][3] == pytest.approx(35.0, abs=0.01)


def test_cooccurrence_lift_matrix_and_guards(tmp_path: Path) -> None:
    """Verify co-occurrence Support/Confidence/Lift and diagonal self-lift.

    Time complexity: O(N + sum(k_i^2)). Space complexity: O(N^2).
    """
    clean_pq = tmp_path / "clean.parquet"
    cooc_pq = tmp_path / "cooc.parquet"
    _write_clean_fixture(clean_pq, _basket_rows())

    stats = compute_item_cooccurrence(clean_pq, cooc_pq, top_n=3)
    assert stats["cooccurrence_cell_count"] == 9
    assert stats["cooccurrence_item_count"] == 3

    with duckdb.connect(":memory:") as conn:
        rows = conn.execute(
            f"""
            SELECT antecedent, consequent, co_count, support, confidence, lift,
                   antecedent_rank, consequent_rank
            FROM read_parquet('{cooc_pq.as_posix()}')
            """
        ).fetchall()

    by_pair = {(r[0], r[1]): r for r in rows}
    a_to_b = by_pair[("Item A", "Item B")]
    assert a_to_b[2] == 3
    assert a_to_b[3] == pytest.approx(0.75, abs=1e-6)
    assert a_to_b[4] == pytest.approx(0.75, abs=1e-6)
    assert a_to_b[5] == pytest.approx(1.0, abs=1e-6)

    b_to_c = by_pair[("Item B", "Item C")]
    assert b_to_c[2] == 1
    assert b_to_c[3] == pytest.approx(0.25, abs=1e-6)
    assert b_to_c[4] == pytest.approx(1.0 / 3.0, abs=1e-6)
    assert b_to_c[5] == pytest.approx(2.0 / 3.0, abs=1e-6)

    diagonal = by_pair[("Item A", "Item A")]
    assert diagonal[2] == 4
    assert diagonal[5] == pytest.approx(1.0, abs=1e-6)

    # Empty input must remain safe (NULLIF guards, zero rows).
    empty_pq = tmp_path / "empty.parquet"
    empty_cooc = tmp_path / "empty_cooc.parquet"
    _write_clean_fixture(empty_pq, [])
    empty_stats = compute_item_cooccurrence(empty_pq, empty_cooc, top_n=3)
    assert empty_stats["cooccurrence_cell_count"] == 0
    assert empty_stats["cooccurrence_max_lift"] == 0.0
