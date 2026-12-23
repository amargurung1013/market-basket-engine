"""K-Means customer / basket segmentation with PCA diagnostics.

Features are aggregated per customer directly in DuckDB from Snappy Parquet
(zero-copy scan), then transformed with NumPy/scikit-learn (no pandas):
1. Recency, frequency, monetary value, basket value/size, units, products, price.
2. ``log1p`` + ``StandardScaler`` for heavy-tailed retail spend distributions.
3. K-Means sweep (k = 2..10) with inertia + silhouette curves.
4. Best k chosen by silhouette score; 2D PCA projection for cluster scatter.

Outputs three Snappy Parquet artifacts:
``customer_segments.parquet``, ``cluster_profiles.parquet``, ``cluster_metrics.parquet``.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import duckdb
import numpy as np
import polars as pl
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from config import (
    CLUSTER_METRICS_PARQUET,
    CLUSTER_PROFILES_PARQUET,
    CUSTOMER_SEGMENTS_PARQUET,
    DEFAULT_CLEAN_PARQUET_PATH,
    configure_logging,
    sql_literal_path,
)

logger = logging.getLogger(__name__)

RAW_FEATURE_COLUMNS: tuple[str, ...] = (
    "recency_days",
    "frequency",
    "monetary",
    "avg_basket_value",
    "avg_basket_size",
    "distinct_products",
    "total_units",
    "avg_unit_price",
)

SEGMENT_COLUMNS: tuple[str, ...] = (
    "customer_id",
    "cluster",
    "pca_x",
    "pca_y",
    *RAW_FEATURE_COLUMNS,
)


def extract_customer_features(
    clean_parquet_path: Path = DEFAULT_CLEAN_PARQUET_PATH,
) -> pl.DataFrame:
    """Aggregate customer-level RFM and basket features via DuckDB.

    SQL Optimization Notes:
    - **Zero-copy Parquet scan & projection pushdown**: Decodes only the seven
      columns needed for aggregation from Snappy row groups.
    - **Single grouped hash aggregation**: Computes recency, frequency,
      monetary, and basket statistics per customer in one vectorized pass.
    - **Zero-division guards**: ``NULLIF(COUNT(DISTINCT invoice_no), 0)`` and
      ``NULLIF(COUNT(*), 0)`` protect average basket metrics.
    - **Arrow handoff**: Returns a Polars DataFrame via Arrow without pandas.

    Time complexity: O(N) single scan + hash aggregation by customer.
    Space complexity: O(C) where C = distinct customers.
    """
    if not clean_parquet_path.exists():
        raise FileNotFoundError(
            f"Clean Parquet dataset not found: {clean_parquet_path}"
        )

    src = sql_literal_path(clean_parquet_path)
    query = f"""
    WITH bounds AS (
        SELECT MAX(invoice_date) AS reference_date
        FROM read_parquet('{src}')
    ),
    per_customer AS (
        SELECT
            customer_id,
            DATE_DIFF(
                'day',
                MAX(invoice_date),
                (SELECT reference_date FROM bounds)
            ) AS recency_days,
            COUNT(DISTINCT invoice_no) AS frequency,
            ROUND(SUM(line_total), 2) AS monetary,
            ROUND(
                SUM(line_total) / NULLIF(CAST(COUNT(DISTINCT invoice_no) AS DOUBLE), 0.0),
                2
            ) AS avg_basket_value,
            ROUND(
                CAST(COUNT(*) AS DOUBLE)
                / NULLIF(CAST(COUNT(DISTINCT invoice_no) AS DOUBLE), 0.0),
                4
            ) AS avg_basket_size,
            COUNT(DISTINCT description) AS distinct_products,
            SUM(quantity) AS total_units,
            ROUND(AVG(unit_price), 2) AS avg_unit_price
        FROM read_parquet('{src}')
        GROUP BY customer_id
    )
    SELECT
        customer_id,
        COALESCE(recency_days, 0) AS recency_days,
        frequency,
        monetary,
        avg_basket_value,
        avg_basket_size,
        distinct_products,
        total_units,
        avg_unit_price
    FROM per_customer
    ORDER BY customer_id ASC
    """
    with duckdb.connect(database=":memory:") as conn:
        arrow_table = conn.sql(query).to_arrow_table()
    return pl.from_arrow(arrow_table)


def segment_customers(
    clean_parquet_path: Path = DEFAULT_CLEAN_PARQUET_PATH,
    segments_parquet_path: Path = CUSTOMER_SEGMENTS_PARQUET,
    profiles_parquet_path: Path = CLUSTER_PROFILES_PARQUET,
    metrics_parquet_path: Path = CLUSTER_METRICS_PARQUET,
    max_k: int = 10,
    random_state: int = 42,
) -> dict[str, float | int]:
    """Fit K-Means customer segmentation, PCA projection, and persist diagnostics.

    Time complexity: O(K * C * I * F) for K-Means sweep (K values, C customers,
    I iterations, F=8 features) + O(C * F^2) PCA.
    Space complexity: O(C * F) scaled feature matrix plus O(C) labels/metrics.
    """
    t0 = time.perf_counter()
    features_df = extract_customer_features(clean_parquet_path)
    n_customers = features_df.height

    segments_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    profiles_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_parquet_path.parent.mkdir(parents=True, exist_ok=True)

    if n_customers == 0:
        empty_segments = pl.DataFrame(
            schema={
                "customer_id": pl.Int64,
                "cluster": pl.Int64,
                "pca_x": pl.Float64,
                "pca_y": pl.Float64,
                **{col: pl.Float64 for col in RAW_FEATURE_COLUMNS},
            }
        )
        empty_profiles = pl.DataFrame(
            schema={
                "cluster": pl.Int64,
                "customer_count": pl.Int64,
                "customer_share": pl.Float64,
                **{col: pl.Float64 for col in RAW_FEATURE_COLUMNS},
            }
        )
        empty_metrics = pl.DataFrame(
            schema={
                "k": pl.Int64,
                "inertia": pl.Float64,
                "silhouette": pl.Float64,
                "is_best": pl.Boolean,
            }
        )
        empty_segments.write_parquet(segments_parquet_path, compression="snappy")
        empty_profiles.write_parquet(profiles_parquet_path, compression="snappy")
        empty_metrics.write_parquet(metrics_parquet_path, compression="snappy")
        logger.info("No customers found; wrote empty segmentation artifacts")
        return {
            "n_customers": 0,
            "best_k": 0,
            "best_silhouette": 0.0,
            "segmentation_seconds": round(time.perf_counter() - t0, 4),
        }

    raw_matrix = (
        features_df.select(list(RAW_FEATURE_COLUMNS)).to_numpy().astype(np.float64)
    )
    log_matrix = np.log1p(np.clip(raw_matrix, 0.0, None))
    scaled = StandardScaler().fit_transform(log_matrix)

    metrics_rows: list[dict[str, object]] = []
    if n_customers < 3:
        labels = np.zeros(n_customers, dtype=np.int64)
        pca_xy = np.zeros((n_customers, 2), dtype=np.float64)
        best_k = 1
        best_silhouette = 0.0
        metrics_rows.append(
            {"k": 1, "inertia": 0.0, "silhouette": 0.0, "is_best": True}
        )
    else:
        upper_k = min(max_k, max(2, n_customers - 1))
        candidate_ks = list(range(2, upper_k + 1))
        fitted: dict[int, tuple[KMeans, np.ndarray, float, float]] = {}

        for k in candidate_ks:
            model = KMeans(n_clusters=k, n_init=10, random_state=random_state)
            labels_k = model.fit_predict(scaled)
            sample_size = min(n_customers, 5_000)
            sil = float(
                silhouette_score(
                    scaled,
                    labels_k,
                    sample_size=sample_size,
                    random_state=random_state,
                )
            )
            fitted[k] = (model, labels_k, float(model.inertia_), sil)
            metrics_rows.append(
                {
                    "k": k,
                    "inertia": round(float(model.inertia_), 4),
                    "silhouette": round(sil, 6),
                    "is_best": False,
                }
            )

        best_k = max(fitted, key=lambda k: fitted[k][3])
        labels = fitted[best_k][1]
        best_silhouette = fitted[best_k][3]
        for row in metrics_rows:
            row["is_best"] = int(row["k"]) == best_k

        pca = PCA(n_components=2, random_state=random_state)
        pca_xy = pca.fit_transform(scaled)

    metrics_df = pl.DataFrame(metrics_rows).with_columns(
        pl.col("k").cast(pl.Int64),
        pl.col("inertia").cast(pl.Float64),
        pl.col("silhouette").cast(pl.Float64),
        pl.col("is_best").cast(pl.Boolean),
    )

    segments_df = features_df.with_columns(
        pl.Series("cluster", labels, dtype=pl.Int64),
        pl.Series("pca_x", np.round(pca_xy[:, 0], 6)),
        pl.Series("pca_y", np.round(pca_xy[:, 1], 6)),
    ).select(list(SEGMENT_COLUMNS))

    profiles_df = (
        segments_df.group_by("cluster")
        .agg(
            [
                pl.len().alias("customer_count"),
                *[
                    pl.col(col).cast(pl.Float64).mean().round(4).alias(col)
                    for col in RAW_FEATURE_COLUMNS
                ],
            ]
        )
        .with_columns(
            pl.col("cluster").cast(pl.Int64),
            pl.col("customer_count").cast(pl.Int64),
            (pl.col("customer_count").cast(pl.Float64) / float(n_customers))
            .round(6)
            .alias("customer_share"),
        )
        .select(
            [
                "cluster",
                "customer_count",
                "customer_share",
                *list(RAW_FEATURE_COLUMNS),
            ]
        )
        .sort("cluster")
    )

    segments_df.write_parquet(segments_parquet_path, compression="snappy")
    profiles_df.write_parquet(profiles_parquet_path, compression="snappy")
    metrics_df.write_parquet(metrics_parquet_path, compression="snappy")

    elapsed = time.perf_counter() - t0
    logger.info(
        "Segmented customers -> %s: customers=%d, best_k=%d, silhouette=%.4f in %.3fs",
        segments_parquet_path,
        n_customers,
        best_k,
        best_silhouette,
        elapsed,
    )
    return {
        "n_customers": int(n_customers),
        "best_k": int(best_k),
        "best_silhouette": round(float(best_silhouette), 6),
        "segmentation_seconds": round(elapsed, 4),
    }


if __name__ == "__main__":
    configure_logging()
    segment_customers()
