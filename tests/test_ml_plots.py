"""Tests for K-Means segmentation, PCA diagnostics, and static chart output."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import duckdb
import polars as pl

from mining.analytics import run_basket_analytics
from mining.engine import mine_association_rules
from ml.segmentation import segment_customers
from plots.charts import generate_all_charts


def _write_segmentation_fixture(path: Path) -> None:
    """Write a deterministic multi-customer Parquet fixture for ML/plot tests.

    Time complexity: O(N). Space complexity: O(N).
    """
    rows: list[dict[str, object]] = []
    base = datetime(2025, 1, 1, 9, 0, 0)
    for customer_idx in range(30):
        customer_id = 2000 + customer_idx
        # Three behavioral groups: low, medium, high spend/frequency.
        group = customer_idx % 3
        invoice_count = 2 + group * 2
        qty_base = 1 + group
        price = 10.0 + group * 25.0
        for inv_idx in range(invoice_count):
            inv = f"INV-{customer_idx}-{inv_idx}"
            purchase_day = base + timedelta(days=(customer_idx * 3 + inv_idx * 5) % 120)
            rows.append(
                {
                    "invoice_no": inv,
                    "stock_code": "SKU-A",
                    "description": "Widget A",
                    "quantity": qty_base,
                    "invoice_date": purchase_day,
                    "unit_price": price,
                    "customer_id": customer_id,
                    "country": "United Kingdom",
                    "line_total": qty_base * price,
                    "dataset_source": "synthetic",
                }
            )
            rows.append(
                {
                    "invoice_no": inv,
                    "stock_code": "SKU-B",
                    "description": "Widget B",
                    "quantity": qty_base,
                    "invoice_date": purchase_day,
                    "unit_price": price * 0.5,
                    "customer_id": customer_id,
                    "country": "United Kingdom",
                    "line_total": qty_base * price * 0.5,
                    "dataset_source": "synthetic",
                }
            )
    pl.DataFrame(rows).write_parquet(path, compression="snappy")


def test_kmeans_segmentation_outputs_and_diagnostics(tmp_path: Path) -> None:
    """Verify K-Means outputs, PCA coordinates, profiles, and metrics.

    Time complexity: O(K * C * I * F) dominated by the small k sweep.
    Space complexity: O(C * F).
    """
    clean_pq = tmp_path / "clean.parquet"
    segments_pq = tmp_path / "segments.parquet"
    profiles_pq = tmp_path / "profiles.parquet"
    metrics_pq = tmp_path / "metrics.parquet"
    _write_segmentation_fixture(clean_pq)

    stats = segment_customers(
        clean_pq,
        segments_pq,
        profiles_pq,
        metrics_pq,
        max_k=6,
    )
    assert stats["n_customers"] == 30
    assert 2 <= int(stats["best_k"]) <= 6
    assert float(stats["best_silhouette"]) > 0.0

    segments = pl.scan_parquet(segments_pq).collect()
    assert segments.height == 30
    assert {"customer_id", "cluster", "pca_x", "pca_y", "monetary"}.issubset(
        set(segments.columns)
    )
    assert segments["cluster"].n_unique() == stats["best_k"]

    with duckdb.connect(":memory:") as conn:
        metrics_rows = conn.execute(
            f"""
            SELECT k, inertia, silhouette, is_best
            FROM read_parquet('{metrics_pq.as_posix()}')
            ORDER BY k
            """
        ).fetchall()
        profile_count = conn.execute(
            f"SELECT COUNT(*) FROM read_parquet('{profiles_pq.as_posix()}')"
        ).fetchone()

    assert [r[0] for r in metrics_rows] == [2, 3, 4, 5, 6]
    assert all(r[1] >= 0.0 for r in metrics_rows)
    assert all(-1.0 <= r[2] <= 1.0 for r in metrics_rows)
    assert sum(1 for r in metrics_rows if r[3]) == 1
    assert profile_count is not None and profile_count[0] == stats["best_k"]

    # Empty input must not crash and should emit valid 0-row Parquet artifacts.
    empty_clean = tmp_path / "empty_clean.parquet"
    pl.DataFrame(
        [],
        schema={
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
        },
    ).write_parquet(empty_clean, compression="snappy")
    empty_stats = segment_customers(
        empty_clean,
        tmp_path / "es.parquet",
        tmp_path / "ep.parquet",
        tmp_path / "em.parquet",
    )
    assert empty_stats["n_customers"] == 0
    assert empty_stats["best_k"] == 0


def test_generate_all_static_charts(tmp_path: Path) -> None:
    """Verify all seven PNG charts are generated from Parquet artifacts.

    Time complexity: O(R + N^2 + C + W*H) plot rendering.
    Space complexity: O(N^2 + C) transient plot buffers.
    """
    data_dir = tmp_path / "data"
    output_dir = tmp_path / "outputs"
    data_dir.mkdir(parents=True)
    clean_pq = data_dir / "clean.parquet"
    _write_segmentation_fixture(clean_pq)

    mine_association_rules(
        clean_pq, data_dir / "association_rules.parquet", min_pair_count=1
    )
    run_basket_analytics(
        clean_pq,
        data_dir / "top_items.parquet",
        data_dir / "basket_size_distribution.parquet",
        data_dir / "item_cooccurrence.parquet",
        top_n=2,
    )
    segment_customers(
        clean_pq,
        data_dir / "customer_segments.parquet",
        data_dir / "cluster_profiles.parquet",
        data_dir / "cluster_metrics.parquet",
        max_k=4,
    )

    stats = generate_all_charts(output_dir=output_dir, data_dir=data_dir)
    assert stats["charts_generated"] == 7
    expected = [
        "support_confidence_lift.png",
        "item_lift_heatmap.png",
        "basket_size_distribution.png",
        "top_items_breakdown.png",
        "kmeans_elbow_silhouette.png",
        "customer_cluster_pca.png",
        "cluster_profile_heatmap.png",
    ]
    for filename in expected:
        chart_path = output_dir / filename
        assert chart_path.exists()
        assert chart_path.stat().st_size > 1_000
