"""Integration tests for new insights, segmentation, and diagnostics API routes."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
from fastapi.testclient import TestClient

import app.main as app_main
from mining.analytics import run_basket_analytics
from mining.engine import mine_association_rules
from ml.segmentation import segment_customers


def _build_artifacts(base_dir: Path) -> dict[str, Path]:
    """Create clean, rules, analytics, and ML artifacts for API tests.

    Time complexity: O(N + sum(k_i^2)). Space complexity: O(N).
    """
    clean_pq = base_dir / "clean_transactions.parquet"
    ts = datetime(2025, 4, 1, 12, 0, 0)
    rows: list[dict[str, object]] = []
    for customer_idx in range(18):
        customer_id = 3000 + customer_idx
        group = customer_idx % 3
        for inv_idx in range(2 + group):
            inv = f"INV-{customer_idx}-{inv_idx}"
            purchase_date = ts + timedelta(days=customer_idx + inv_idx)
            for desc, price in (("Coffee Beans", 20.0), ("Espresso Cups", 12.0)):
                rows.append(
                    {
                        "invoice_no": inv,
                        "stock_code": f"SKU-{desc[:3].upper()}",
                        "description": desc,
                        "quantity": 1 + group,
                        "invoice_date": purchase_date,
                        "unit_price": price,
                        "customer_id": customer_id,
                        "country": "United Kingdom",
                        "line_total": (1 + group) * price,
                        "dataset_source": "synthetic",
                    }
                )
    pl.DataFrame(rows).write_parquet(clean_pq, compression="snappy")

    rules_pq = base_dir / "association_rules.parquet"
    anomalies_pq = base_dir / "anomalies.parquet"
    mine_association_rules(clean_pq, rules_pq, min_pair_count=1)

    paths = {
        "clean": clean_pq,
        "rules": rules_pq,
        "anomalies": anomalies_pq,
        "top_items": base_dir / "top_items.parquet",
        "basket_distribution": base_dir / "basket_size_distribution.parquet",
        "cooccurrence": base_dir / "item_cooccurrence.parquet",
        "segments": base_dir / "customer_segments.parquet",
        "profiles": base_dir / "cluster_profiles.parquet",
        "metrics": base_dir / "cluster_metrics.parquet",
    }
    run_basket_analytics(
        clean_pq,
        paths["top_items"],
        paths["basket_distribution"],
        paths["cooccurrence"],
        top_n=2,
    )
    segment_customers(
        clean_pq,
        paths["segments"],
        paths["profiles"],
        paths["metrics"],
        max_k=4,
    )
    return paths


def _monkeypatch_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    paths: dict[str, Path],
    outputs_dir: Path | None = None,
) -> None:
    """Patch module-level artifact path constants on ``app.main``.

    Time complexity: O(1). Space complexity: O(1).
    """
    monkeypatch.setattr(app_main, "CLEAN_PARQUET", paths["clean"])
    monkeypatch.setattr(app_main, "RULES_PARQUET", paths["rules"])
    monkeypatch.setattr(app_main, "ANOMALIES_PARQUET", paths["anomalies"])
    monkeypatch.setattr(app_main, "TOP_ITEMS_PARQUET", paths["top_items"])
    monkeypatch.setattr(
        app_main, "BASKET_DISTRIBUTION_PARQUET", paths["basket_distribution"]
    )
    monkeypatch.setattr(app_main, "COOCCURRENCE_PARQUET", paths["cooccurrence"])
    monkeypatch.setattr(app_main, "CUSTOMER_SEGMENTS_PARQUET", paths["segments"])
    monkeypatch.setattr(app_main, "CLUSTER_PROFILES_PARQUET", paths["profiles"])
    monkeypatch.setattr(app_main, "CLUSTER_METRICS_PARQUET", paths["metrics"])
    if outputs_dir is not None:
        monkeypatch.setattr(app_main, "OUTPUTS_DIR", outputs_dir)


def test_new_insight_endpoints_200(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify new insight, segmentation, and diagnostics endpoints return 200.

    Time complexity: O(N). Space complexity: O(N).
    """
    paths = _build_artifacts(tmp_path)
    outputs_dir = tmp_path / "outputs"
    outputs_dir.mkdir()
    (outputs_dir / "customer_cluster_pca.png").write_bytes(b"fake-png")
    _monkeypatch_artifacts(monkeypatch, paths, outputs_dir)
    client = TestClient(app_main.app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["insights_parquet_ready"] is True
    assert health.json()["ml_parquet_ready"] is True

    sc_resp = client.get("/api/insights/support-confidence")
    assert sc_resp.status_code == 200
    sc_data = sc_resp.json()
    assert sc_data["total_rules"] == 2
    assert sc_data["points"][0]["lift"] >= 1.0

    heat_resp = client.get("/api/insights/item-heatmap")
    assert heat_resp.status_code == 200
    heat_data = heat_resp.json()
    assert len(heat_data["products"]) == 2
    assert len(heat_data["cells"]) == 4

    basket_resp = client.get("/api/insights/baskets")
    assert basket_resp.status_code == 200
    basket_data = basket_resp.json()
    assert len(basket_data["distribution"]) >= 1
    assert len(basket_data["top_items"]) == 2
    assert basket_data["top_items"][0]["total_revenue"] > 0.0

    seg_resp = client.get("/api/segments")
    assert seg_resp.status_code == 200
    seg_data = seg_resp.json()
    assert seg_data["n_customers"] == 18
    assert 2 <= seg_data["best_k"] <= 4
    assert len(seg_data["points"]) == 18
    assert len(seg_data["clusters"]) == seg_data["best_k"]

    diag_resp = client.get("/api/ml/diagnostics")
    assert diag_resp.status_code == 200
    diag_data = diag_resp.json()
    assert len(diag_data["metrics"]) == 3
    assert "/outputs/customer_cluster_pca.png" in diag_data["charts"]


def test_new_insight_endpoints_404_when_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify new endpoints return 404 when required Parquet artifacts are absent.

    Time complexity: O(1). Space complexity: O(1).
    """
    missing = {
        "clean": tmp_path / "m_clean.parquet",
        "rules": tmp_path / "m_rules.parquet",
        "anomalies": tmp_path / "m_anom.parquet",
        "top_items": tmp_path / "m_top.parquet",
        "basket_distribution": tmp_path / "m_dist.parquet",
        "cooccurrence": tmp_path / "m_cooc.parquet",
        "segments": tmp_path / "m_seg.parquet",
        "profiles": tmp_path / "m_prof.parquet",
        "metrics": tmp_path / "m_metrics.parquet",
    }
    _monkeypatch_artifacts(monkeypatch, missing)
    client = TestClient(app_main.app)

    assert client.get("/api/insights/support-confidence").status_code == 404
    assert client.get("/api/insights/item-heatmap").status_code == 404
    assert client.get("/api/insights/baskets").status_code == 404
    assert client.get("/api/segments").status_code == 404
    assert client.get("/api/ml/diagnostics").status_code == 404
