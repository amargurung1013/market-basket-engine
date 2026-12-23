"""Integration tests for FastAPI endpoints using TestClient and Parquet fixtures."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import polars as pl
import pytest
from fastapi.testclient import TestClient

import app.main as app_main
from mining.engine import detect_bulk_anomalies, mine_association_rules


def _create_populated_parquets(base_dir: Path) -> tuple[Path, Path, Path]:
    """Generate deterministic Parquet fixtures for API integration tests.

    Time complexity: O(N). Space complexity: O(N).
    """
    clean_pq = base_dir / "clean_transactions.parquet"
    rules_pq = base_dir / "association_rules.parquet"
    anom_pq = base_dir / "anomalies.parquet"
    ts = datetime(2025, 3, 1, 12, 0, 0)

    rows: list[dict[str, object]] = []
    for idx in range(15):
        inv = f"INV-{idx}"
        rows.append(
            {
                "invoice_no": inv,
                "stock_code": "SKU-1",
                "description": "Espresso Machine Pro",
                "quantity": 1,
                "invoice_date": ts,
                "unit_price": 300.0,
                "customer_id": 1000 + idx,
                "country": "United Kingdom",
                "line_total": 300.0,
                "dataset_source": "uci",
            }
        )
        rows.append(
            {
                "invoice_no": inv,
                "stock_code": "SKU-2",
                "description": "Artisan Coffee Beans",
                "quantity": 2,
                "invoice_date": ts,
                "unit_price": 25.0,
                "customer_id": 1000 + idx,
                "country": "United Kingdom",
                "line_total": 50.0,
                "dataset_source": "uci",
            }
        )
    rows.append(
        {
            "invoice_no": "INV-BULK",
            "stock_code": "SKU-2",
            "description": "Artisan Coffee Beans",
            "quantity": 200,
            "invoice_date": ts,
            "unit_price": 25.0,
            "customer_id": 9999,
            "country": "Germany",
            "line_total": 5000.0,
            "dataset_source": "uci",
        }
    )

    df = pl.DataFrame(rows)
    df.write_parquet(clean_pq, compression="snappy")

    mine_association_rules(clean_pq, rules_pq, min_pair_count=1)
    detect_bulk_anomalies(clean_pq, anom_pq, z_threshold=3.0)
    return clean_pq, rules_pq, anom_pq


def _create_empty_parquets(base_dir: Path) -> tuple[Path, Path, Path]:
    """Generate valid-schema 0-row Parquet fixtures for empty-dataset API tests.

    Time complexity: O(1). Space complexity: O(1).
    """
    clean_pq = base_dir / "empty_clean.parquet"
    rules_pq = base_dir / "empty_rules.parquet"
    anom_pq = base_dir / "empty_anom.parquet"

    clean_schema = {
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
    pl.DataFrame([], schema=clean_schema).write_parquet(clean_pq, compression="snappy")
    mine_association_rules(clean_pq, rules_pq, min_pair_count=1)
    detect_bulk_anomalies(clean_pq, anom_pq, z_threshold=3.0)
    return clean_pq, rules_pq, anom_pq


def test_api_200_responses_populated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify HTTP 200 payloads across /api/metrics, /api/recommendations, and /api/anomalies.

    Time complexity: O(N). Space complexity: O(N).
    """
    clean_pq, rules_pq, anom_pq = _create_populated_parquets(tmp_path)
    monkeypatch.setattr(app_main, "CLEAN_PARQUET", clean_pq)
    monkeypatch.setattr(app_main, "RULES_PARQUET", rules_pq)
    monkeypatch.setattr(app_main, "ANOMALIES_PARQUET", anom_pq)

    client = TestClient(app_main.app)

    metrics_resp = client.get("/api/metrics")
    assert metrics_resp.status_code == 200
    metrics = metrics_resp.json()
    assert metrics["dataset_source"] == "uci"
    assert metrics["clean_transactions"] == 31
    assert metrics["association_rules_count"] == 2
    assert metrics["anomalies_count"] == 1
    assert "Espresso Machine Pro" in metrics["available_products"]

    rec_resp = client.get(
        "/api/recommendations", params={"product": "Espresso Machine Pro"}
    )
    assert rec_resp.status_code == 200
    rec = rec_resp.json()
    assert rec["total_matches"] == 1
    assert rec["recommendations"][0]["consequent"] == "Artisan Coffee Beans"
    assert rec["recommendations"][0]["lift"] > 0.0

    anom_resp = client.get("/api/anomalies", params={"min_z": 3.0, "limit": 10})
    assert anom_resp.status_code == 200
    anom = anom_resp.json()
    assert anom["total_anomalies"] == 1
    assert anom["anomalies"][0]["invoice_no"] == "INV-BULK"
    assert anom["anomalies"][0]["z_score"] > 3.0


def test_api_empty_datasets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify /api/metrics and /api/anomalies return 200 and /api/recommendations returns 404 on empty Parquet files.

    Time complexity: O(1). Space complexity: O(1).
    """
    clean_pq, rules_pq, anom_pq = _create_empty_parquets(tmp_path)
    monkeypatch.setattr(app_main, "CLEAN_PARQUET", clean_pq)
    monkeypatch.setattr(app_main, "RULES_PARQUET", rules_pq)
    monkeypatch.setattr(app_main, "ANOMALIES_PARQUET", anom_pq)

    client = TestClient(app_main.app)

    metrics_resp = client.get("/api/metrics")
    assert metrics_resp.status_code == 200
    assert metrics_resp.json()["clean_transactions"] == 0
    assert metrics_resp.json()["avg_basket_value"] == 0.0
    assert metrics_resp.json()["dataset_source"] == "unknown"

    anom_resp = client.get("/api/anomalies")
    assert anom_resp.status_code == 200
    assert anom_resp.json()["total_anomalies"] == 0
    assert anom_resp.json()["anomalies"] == []

    rec_resp = client.get("/api/recommendations", params={"product": "Anything"})
    assert rec_resp.status_code == 404


def test_api_404_missing_parquet_and_invalid_product(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify HTTP 404 when Parquet files are missing or queried product has no rules.

    Time complexity: O(1). Space complexity: O(1).
    """
    client = TestClient(app_main.app)

    # Case 1: Missing Parquet files across all endpoints
    monkeypatch.setattr(app_main, "CLEAN_PARQUET", tmp_path / "missing_clean.parquet")
    monkeypatch.setattr(app_main, "RULES_PARQUET", tmp_path / "missing_rules.parquet")
    monkeypatch.setattr(
        app_main, "ANOMALIES_PARQUET", tmp_path / "missing_anom.parquet"
    )

    assert client.get("/api/metrics").status_code == 404
    assert (
        client.get("/api/recommendations", params={"product": "Test"}).status_code
        == 404
    )
    assert client.get("/api/anomalies").status_code == 404

    # Case 2: Valid Parquet files, invalid/unknown product name
    clean_pq, rules_pq, anom_pq = _create_populated_parquets(tmp_path)
    monkeypatch.setattr(app_main, "CLEAN_PARQUET", clean_pq)
    monkeypatch.setattr(app_main, "RULES_PARQUET", rules_pq)
    monkeypatch.setattr(app_main, "ANOMALIES_PARQUET", anom_pq)

    bad_product = client.get(
        "/api/recommendations", params={"product": "NonExistentSKU_999"}
    )
    assert bad_product.status_code == 404


def test_api_422_validation_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify FastAPI Pydantic query validation returns HTTP 422 on invalid parameters.

    Time complexity: O(1). Space complexity: O(1).
    """
    clean_pq, rules_pq, anom_pq = _create_populated_parquets(tmp_path)
    monkeypatch.setattr(app_main, "CLEAN_PARQUET", clean_pq)
    monkeypatch.setattr(app_main, "RULES_PARQUET", rules_pq)
    monkeypatch.setattr(app_main, "ANOMALIES_PARQUET", anom_pq)

    client = TestClient(app_main.app)

    assert client.get("/api/recommendations").status_code == 422
    assert client.get("/api/recommendations", params={"product": ""}).status_code == 422
    assert (
        client.get("/api/recommendations", params={"product": "   "}).status_code == 422
    )
    assert (
        client.get(
            "/api/recommendations",
            params={"product": "Espresso Machine Pro", "limit": 0},
        ).status_code
        == 422
    )
    assert client.get("/api/anomalies", params={"min_z": -0.5}).status_code == 422
    assert client.get("/api/anomalies", params={"limit": 1000}).status_code == 422
