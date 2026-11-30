"""Unit tests for DuckDB market basket association rules and Z-score anomaly detection."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import duckdb
import polars as pl
import pytest

from mining.engine import detect_bulk_anomalies, mine_association_rules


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
    df = pl.DataFrame(rows, schema=schema)
    df.write_parquet(path, compression="snappy")


def test_association_rules_math_and_nullif_protection(tmp_path: Path) -> None:
    """Verify Support, Confidence, Lift math and NULLIF safety on empty datasets.

    Fixture baskets:
    - INV-1: {Item A, Item B}
    - INV-2: {Item A, Item B}
    - INV-3: {Item A, Item C}
    - INV-4: {Item D}

    Expected for Item A -> Item B:
    - pair_count=2, total_baskets=4, antecedent_count=3, consequent_count=2
    - support = 2 / 4 = 0.5
    - confidence = 2 / 3 = 0.666667
    - lift = (2 / 3) / (2 / 4) = 1.333333

    Time complexity: O(N + sum(k_i^2)). Space complexity: O(N).
    """
    clean_pq = tmp_path / "clean.parquet"
    rules_pq = tmp_path / "rules.parquet"
    ts = datetime(2025, 1, 10, 9, 0, 0)

    baskets = [
        ("INV-1", "A", "Item A"),
        ("INV-1", "B", "Item B"),
        ("INV-2", "A", "Item A"),
        ("INV-2", "B", "Item B"),
        ("INV-3", "A", "Item A"),
        ("INV-3", "C", "Item C"),
        ("INV-4", "D", "Item D"),
    ]
    rows = [
        {
            "invoice_no": inv,
            "stock_code": code,
            "description": desc,
            "quantity": 1,
            "invoice_date": ts,
            "unit_price": 10.0,
            "customer_id": 1001,
            "country": "United Kingdom",
            "line_total": 10.0,
            "dataset_source": "synthetic",
        }
        for inv, code, desc in baskets
    ]
    _write_clean_fixture(clean_pq, rows)

    stats = mine_association_rules(
        clean_parquet_path=clean_pq,
        rules_parquet_path=rules_pq,
        min_pair_count=1,
    )
    assert stats["rule_count"] == 4

    with duckdb.connect(":memory:") as conn:
        row = conn.execute(
            f"""
            SELECT pair_count, antecedent_count, consequent_count, total_baskets,
                   support, confidence, lift
            FROM read_parquet('{rules_pq.as_posix()}')
            WHERE antecedent = 'Item A' AND consequent = 'Item B'
            """
        ).fetchone()

    assert row is not None
    assert row[0] == 2
    assert row[1] == 3
    assert row[2] == 2
    assert row[3] == 4
    assert row[4] == pytest.approx(0.5, abs=1e-6)
    assert row[5] == pytest.approx(2.0 / 3.0, abs=1e-6)
    assert row[6] == pytest.approx(4.0 / 3.0, abs=1e-6)

    # Empty input must not divide by zero thanks to NULLIF guards.
    empty_pq = tmp_path / "empty_clean.parquet"
    empty_rules_pq = tmp_path / "empty_rules.parquet"
    _write_clean_fixture(empty_pq, [])
    empty_stats = mine_association_rules(
        clean_parquet_path=empty_pq,
        rules_parquet_path=empty_rules_pq,
        min_pair_count=1,
    )
    assert empty_stats["rule_count"] == 0
    assert empty_stats["max_lift"] == 0.0


def test_anomaly_detection_z_score_and_zero_variance_edges(tmp_path: Path) -> None:
    """Verify Z > 3.0 detection and zero-variance / n=1 partition edge cases.

    Time complexity: O(N log(N / P)). Space complexity: O(N).
    """
    clean_pq = tmp_path / "clean_anom.parquet"
    anom_pq = tmp_path / "anomalies.parquet"
    ts = datetime(2025, 1, 10, 9, 0, 0)

    rows: list[dict[str, object]] = []
    # 19 normal orders + 1 extreme bulk outlier for Widget Alpha (Z > 3.0)
    for idx in range(19):
        rows.append(
            {
                "invoice_no": f"INV-A-{idx}",
                "stock_code": "W-ALPHA",
                "description": "Widget Alpha",
                "quantity": 2,
                "invoice_date": ts,
                "unit_price": 15.0,
                "customer_id": 2000 + idx,
                "country": "Germany",
                "line_total": 30.0,
                "dataset_source": "synthetic",
            }
        )
    rows.append(
        {
            "invoice_no": "INV-A-BULK",
            "stock_code": "W-ALPHA",
            "description": "Widget Alpha",
            "quantity": 100,
            "invoice_date": ts,
            "unit_price": 15.0,
            "customer_id": 2999,
            "country": "Germany",
            "line_total": 1500.0,
            "dataset_source": "synthetic",
        }
    )

    # Zero-variance partition (STDDEV_SAMP = 0 -> NULLIF protects division)
    for idx in range(5):
        rows.append(
            {
                "invoice_no": f"INV-B-{idx}",
                "stock_code": "C-BETA",
                "description": "Constant Beta",
                "quantity": 5,
                "invoice_date": ts,
                "unit_price": 20.0,
                "customer_id": 3000 + idx,
                "country": "France",
                "line_total": 100.0,
                "dataset_source": "synthetic",
            }
        )

    # Singleton partition (n = 1 -> STDDEV_SAMP is NULL)
    rows.append(
        {
            "invoice_no": "INV-G-0",
            "stock_code": "S-GAMMA",
            "description": "Singleton Gamma",
            "quantity": 50,
            "invoice_date": ts,
            "unit_price": 10.0,
            "customer_id": 4000,
            "country": "Spain",
            "line_total": 500.0,
            "dataset_source": "synthetic",
        }
    )

    _write_clean_fixture(clean_pq, rows)
    stats = detect_bulk_anomalies(
        clean_parquet_path=clean_pq,
        anomalies_parquet_path=anom_pq,
        z_threshold=3.0,
    )

    assert stats["anomaly_count"] == 1
    assert stats["max_z_score"] > 3.0

    with duckdb.connect(":memory:") as conn:
        flagged = conn.execute(
            f"SELECT invoice_no, description, quantity, z_score FROM read_parquet('{anom_pq.as_posix()}')"
        ).fetchall()

    assert len(flagged) == 1
    assert flagged[0][0] == "INV-A-BULK"
    assert flagged[0][1] == "Widget Alpha"
    assert flagged[0][2] == 100
    assert flagged[0][3] > 3.0
