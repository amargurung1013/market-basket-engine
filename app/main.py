"""Async FastAPI serving layer backed by zero-copy DuckDB Parquet queries.

Exposes ``/api/metrics``, ``/api/recommendations``, and ``/api/anomalies`` with
strict Pydantic v2 response models while serving the single-file Tailwind CSS +
Chart.js dashboard at ``/``.
"""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from typing import Any

import duckdb
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from config import (
    BASKET_DISTRIBUTION_PARQUET,
    CLUSTER_METRICS_PARQUET,
    CLUSTER_PROFILES_PARQUET,
    COOCCURRENCE_PARQUET,
    CUSTOMER_SEGMENTS_PARQUET,
    DEFAULT_ANOMALIES_PARQUET,
    DEFAULT_CLEAN_PARQUET_PATH,
    DEFAULT_RULES_PARQUET,
    OUTPUTS_DIR,
    STATIC_DIR,
    TOP_ITEMS_PARQUET,
    configure_logging,
    sql_literal_path,
)

configure_logging()
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
STATIC_INDEX = STATIC_DIR / "index.html"

CLEAN_PARQUET = DEFAULT_CLEAN_PARQUET_PATH
RULES_PARQUET = DEFAULT_RULES_PARQUET
ANOMALIES_PARQUET = DEFAULT_ANOMALIES_PARQUET


class TopProductMetric(BaseModel):
    """Revenue and volume breakdown for a top-performing SKU.

    Space complexity: O(1) per record.
    """

    model_config = ConfigDict(frozen=True)

    description: str
    stock_code: str
    order_lines: int
    total_units: int
    total_revenue: float


class MetricsResponse(BaseModel):
    """Aggregate KPI payload returned by ``GET /api/metrics``.

    Space complexity: O(P) where P is the number of catalog products.
    """

    model_config = ConfigDict(frozen=True)

    dataset_source: str
    clean_transactions: int
    distinct_invoices: int
    distinct_products: int
    distinct_customers: int
    total_revenue: float
    avg_basket_value: float
    association_rules_count: int
    anomalies_count: int
    max_lift: float
    max_z_score: float
    top_products: list[TopProductMetric]
    available_products: list[str]
    query_time_ms: float


class RecommendationItem(BaseModel):
    """Single market basket association rule recommendation.

    Space complexity: O(1).
    """

    model_config = ConfigDict(frozen=True)

    antecedent: str
    consequent: str
    pair_count: int
    antecedent_count: int
    consequent_count: int
    support: float = Field(..., ge=0.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    lift: float = Field(..., ge=0.0)


class RecommendationsResponse(BaseModel):
    """Response schema for ``GET /api/recommendations``.

    Space complexity: O(K) where K is the returned limit.
    """

    model_config = ConfigDict(frozen=True)

    product: str
    total_matches: int
    recommendations: list[RecommendationItem]
    query_time_ms: float


class AnomalyItem(BaseModel):
    """Single anomalous bulk-order transaction exceeding Z-score threshold.

    Space complexity: O(1).
    """

    model_config = ConfigDict(frozen=True)

    invoice_no: str
    stock_code: str
    description: str
    customer_id: int
    quantity: int
    unit_price: float
    line_total: float
    invoice_date: str
    country: str
    mean_qty: float
    stddev_qty: float
    z_score: float


class AnomaliesResponse(BaseModel):
    """Response schema for ``GET /api/anomalies``.

    Space complexity: O(K) where K is the returned limit.
    """

    model_config = ConfigDict(frozen=True)

    total_anomalies: int
    min_z_filter: float
    product_filter: str | None
    anomalies: list[AnomalyItem]
    query_time_ms: float


class HealthResponse(BaseModel):
    """Liveness and Parquet artifact readiness payload."""

    model_config = ConfigDict(frozen=True)

    status: str
    clean_parquet_ready: bool
    rules_parquet_ready: bool
    anomalies_parquet_ready: bool
    insights_parquet_ready: bool
    ml_parquet_ready: bool


class SupportConfidencePoint(BaseModel):
    """Single association rule point for the Support/Confidence/Lift bubble chart.

    Space complexity: O(1).
    """

    model_config = ConfigDict(frozen=True)

    antecedent: str
    consequent: str
    support: float = Field(..., ge=0.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    lift: float = Field(..., ge=0.0)


class SupportConfidenceResponse(BaseModel):
    """Response schema for ``GET /api/insights/support-confidence``.

    Space complexity: O(R) where R = association rule count.
    """

    model_config = ConfigDict(frozen=True)

    total_rules: int
    points: list[SupportConfidencePoint]
    query_time_ms: float


class HeatmapCell(BaseModel):
    """Single antecedent/consequent cell in the top-N Lift heatmap.

    Space complexity: O(1).
    """

    model_config = ConfigDict(frozen=True)

    antecedent: str
    consequent: str
    co_count: int
    support: float = Field(..., ge=0.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    lift: float = Field(..., ge=0.0)


class ItemHeatmapResponse(BaseModel):
    """Response schema for ``GET /api/insights/item-heatmap``.

    Space complexity: O(N^2) for the top-N item matrix.
    """

    model_config = ConfigDict(frozen=True)

    products: list[str]
    cells: list[HeatmapCell]
    query_time_ms: float


class BasketSizePoint(BaseModel):
    """Invoice count and average value for one basket-size bucket.

    Space complexity: O(1).
    """

    model_config = ConfigDict(frozen=True)

    basket_size: int
    invoice_count: int
    invoice_share: float = Field(..., ge=0.0, le=1.0)
    avg_basket_value: float


class TopItemBreakdown(BaseModel):
    """Revenue, unit, and penetration breakdown for a top-selling SKU.

    Space complexity: O(1).
    """

    model_config = ConfigDict(frozen=True)

    description: str
    stock_code: str
    order_lines: int
    total_units: int
    total_revenue: float
    basket_count: int
    basket_penetration: float


class BasketInsightsResponse(BaseModel):
    """Response schema for ``GET /api/insights/baskets``.

    Space complexity: O(B + P).
    """

    model_config = ConfigDict(frozen=True)

    distribution: list[BasketSizePoint]
    top_items: list[TopItemBreakdown]
    query_time_ms: float


class ClusterProfileMetric(BaseModel):
    """Average RFM/basket feature profile for one K-Means cluster.

    Space complexity: O(1).
    """

    model_config = ConfigDict(frozen=True)

    cluster: int
    customer_count: int
    customer_share: float
    recency_days: float
    frequency: float
    monetary: float
    avg_basket_value: float
    avg_basket_size: float
    distinct_products: float
    total_units: float
    avg_unit_price: float


class CustomerSegmentPoint(BaseModel):
    """2D PCA customer projection with cluster assignment.

    Space complexity: O(1).
    """

    model_config = ConfigDict(frozen=True)

    customer_id: int
    cluster: int
    pca_x: float
    pca_y: float
    recency_days: float
    frequency: float
    monetary: float
    avg_basket_size: float


class SegmentsResponse(BaseModel):
    """Response schema for ``GET /api/segments``.

    Space complexity: O(C) where C = customers.
    """

    model_config = ConfigDict(frozen=True)

    n_customers: int
    best_k: int
    best_silhouette: float
    clusters: list[ClusterProfileMetric]
    points: list[CustomerSegmentPoint]
    query_time_ms: float


class ClusterMetricPoint(BaseModel):
    """Inertia and silhouette score for one candidate cluster count k.

    Space complexity: O(1).
    """

    model_config = ConfigDict(frozen=True)

    k: int
    inertia: float
    silhouette: float
    is_best: bool


class MlDiagnosticsResponse(BaseModel):
    """Response schema for ``GET /api/ml/diagnostics``.

    Space complexity: O(K + F) for elbow points and chart URLs.
    """

    model_config = ConfigDict(frozen=True)

    best_k: int
    metrics: list[ClusterMetricPoint]
    charts: list[str]
    query_time_ms: float


app = FastAPI(
    title="High-Throughput E-Commerce Market Basket & Anomaly Mining Engine",
    version="2.0.0",
    description=(
        "Polars Lazy ETL + DuckDB Zero-Copy Parquet Analytics + "
        "K-Means Segmentation + FastAPI Showcase"
    ),
)

OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")


def _ensure_files_exist(
    paths: tuple[Path, ...], label: str = "Analytical Parquet datasets"
) -> None:
    """Raise HTTP 404 when any required Parquet artifact is missing.

    Time complexity: O(K) for K paths. Space complexity: O(K).
    """
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise HTTPException(
            status_code=404,
            detail=f"{label} missing: {', '.join(missing)}",
        )


def _ensure_datasets_exist() -> None:
    """Verify the core clean/rules/anomalies Parquet datasets exist before querying.

    Time complexity: O(1). Space complexity: O(1).
    """
    _ensure_files_exist((CLEAN_PARQUET, RULES_PARQUET, ANOMALIES_PARQUET))


def _query_metrics_sync() -> MetricsResponse:
    """Execute zero-copy DuckDB aggregations across Parquet files.

    SQL Optimization Notes:
    - **Parquet metadata & column pruning**: Each CTE reads only required columns
      from Snappy-compressed Parquet files.
    - **Zero-division guard**: ``NULLIF(COUNT(DISTINCT invoice_no), 0)`` protects
      average basket value calculation.

    Time complexity: O(N + R + A) single scan across clean, rules, and anomalies Parquet files.
    Space complexity: O(P) where P is distinct product count.
    """
    t0 = time.perf_counter()
    _ensure_datasets_exist()

    clean_src = sql_literal_path(CLEAN_PARQUET)
    rules_src = sql_literal_path(RULES_PARQUET)
    anom_src = sql_literal_path(ANOMALIES_PARQUET)

    with duckdb.connect(database=":memory:", read_only=False) as conn:
        schema_rows = conn.execute(
            f"DESCRIBE SELECT * FROM read_parquet('{clean_src}')"
        ).fetchall()
        columns = {str(r[0]) for r in schema_rows}

        dataset_source = "unknown"
        if "dataset_source" in columns:
            src_row = conn.execute(
                f"SELECT dataset_source FROM read_parquet('{clean_src}') LIMIT 1"
            ).fetchone()
            if src_row and src_row[0] is not None:
                dataset_source = str(src_row[0])

        tx_stats: tuple[Any, ...] | None = conn.execute(
            f"""
            SELECT
                COUNT(*) AS clean_transactions,
                COUNT(DISTINCT invoice_no) AS distinct_invoices,
                COUNT(DISTINCT description) AS distinct_products,
                COUNT(DISTINCT customer_id) AS distinct_customers,
                COALESCE(ROUND(SUM(line_total), 2), 0.0) AS total_revenue,
                COALESCE(
                    ROUND(SUM(line_total) / NULLIF(CAST(COUNT(DISTINCT invoice_no) AS DOUBLE), 0.0), 2),
                    0.0
                ) AS avg_basket_value
            FROM read_parquet('{clean_src}')
            """
        ).fetchone()

        rules_stats: tuple[Any, ...] | None = conn.execute(
            f"""
            SELECT
                COUNT(*) AS rules_count,
                COALESCE(MAX(lift), 0.0) AS max_lift
            FROM read_parquet('{rules_src}')
            """
        ).fetchone()

        anom_stats: tuple[Any, ...] | None = conn.execute(
            f"""
            SELECT
                COUNT(*) AS anomalies_count,
                COALESCE(MAX(z_score), 0.0) AS max_z_score
            FROM read_parquet('{anom_src}')
            """
        ).fetchone()

        top_rows = conn.execute(
            f"""
            SELECT
                description,
                MIN(stock_code) AS stock_code,
                COUNT(*) AS order_lines,
                SUM(quantity) AS total_units,
                ROUND(SUM(line_total), 2) AS total_revenue
            FROM read_parquet('{clean_src}')
            GROUP BY description
            ORDER BY total_revenue DESC
            LIMIT 10
            """
        ).fetchall()

        product_rows = conn.execute(
            f"""
            SELECT DISTINCT antecedent
            FROM read_parquet('{rules_src}')
            ORDER BY antecedent ASC
            """
        ).fetchall()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert tx_stats is not None and rules_stats is not None and anom_stats is not None

    top_products = [
        TopProductMetric(
            description=str(r[0]),
            stock_code=str(r[1]),
            order_lines=int(r[2]),
            total_units=int(r[3]),
            total_revenue=float(r[4]),
        )
        for r in top_rows
    ]
    available_products = [str(r[0]) for r in product_rows]

    logger.info("GET /api/metrics served via DuckDB in %.2f ms", elapsed_ms)
    return MetricsResponse(
        dataset_source=dataset_source,
        clean_transactions=int(tx_stats[0]),
        distinct_invoices=int(tx_stats[1]),
        distinct_products=int(tx_stats[2]),
        distinct_customers=int(tx_stats[3]),
        total_revenue=float(tx_stats[4]),
        avg_basket_value=float(tx_stats[5]),
        association_rules_count=int(rules_stats[0]),
        anomalies_count=int(anom_stats[0]),
        max_lift=round(float(rules_stats[1]), 4),
        max_z_score=round(float(anom_stats[1]), 4),
        top_products=top_products,
        available_products=available_products,
        query_time_ms=round(elapsed_ms, 2),
    )


def _query_recommendations_sync(product: str, limit: int) -> RecommendationsResponse:
    """Query association rules for a target antecedent product via DuckDB.

    SQL Optimization Notes:
    - **Predicate pushdown**: Filters ``association_rules.parquet`` with
      ``LOWER(antecedent) = LOWER(?)`` directly during Parquet scan.
    - **Top-K sort**: Uses DuckDB's top-N heap sort for ``ORDER BY lift DESC LIMIT ?``.

    Time complexity: O(R log K) where R is rules count and K is ``limit``.
    Space complexity: O(K).
    """
    t0 = time.perf_counter()
    _ensure_datasets_exist()
    rules_src = sql_literal_path(RULES_PARQUET)
    normalized_product = product.strip()
    if not normalized_product:
        raise HTTPException(
            status_code=422, detail="Query parameter 'product' must not be blank"
        )

    with duckdb.connect(database=":memory:") as conn:
        count_row = conn.execute(
            f"""
            SELECT COUNT(*)
            FROM read_parquet('{rules_src}')
            WHERE LOWER(antecedent) = LOWER(?)
            """,
            [normalized_product],
        ).fetchone()
        total_matches = int(count_row[0]) if count_row else 0

        if total_matches == 0:
            raise HTTPException(
                status_code=404,
                detail=f"No recommendations found for product '{normalized_product}'",
            )

        rows = conn.execute(
            f"""
            SELECT
                antecedent,
                consequent,
                pair_count,
                antecedent_count,
                consequent_count,
                support,
                confidence,
                lift
            FROM read_parquet('{rules_src}')
            WHERE LOWER(antecedent) = LOWER(?)
            ORDER BY lift DESC, confidence DESC, pair_count DESC
            LIMIT ?
            """,
            [normalized_product, limit],
        ).fetchall()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    recommendations = [
        RecommendationItem(
            antecedent=str(r[0]),
            consequent=str(r[1]),
            pair_count=int(r[2]),
            antecedent_count=int(r[3]),
            consequent_count=int(r[4]),
            support=float(r[5]),
            confidence=float(r[6]),
            lift=float(r[7]),
        )
        for r in rows
    ]

    logger.info(
        "GET /api/recommendations product=%r matches=%d returned=%d in %.2f ms",
        normalized_product,
        total_matches,
        len(recommendations),
        elapsed_ms,
    )
    return RecommendationsResponse(
        product=recommendations[0].antecedent
        if recommendations
        else normalized_product,
        total_matches=total_matches,
        recommendations=recommendations,
        query_time_ms=round(elapsed_ms, 2),
    )


def _query_anomalies_sync(
    limit: int,
    min_z: float,
    product: str | None,
) -> AnomaliesResponse:
    """Query Z-score bulk-order anomalies directly from ``anomalies.parquet``.

    SQL Optimization Notes:
    - **Predicate pushdown**: Pushes ``z_score >= ?`` and optional product filter
      into the DuckDB Parquet scanner before sorting/limiting.

    Time complexity: O(A log K) where A is anomaly rows and K is ``limit``.
    Space complexity: O(K).
    """
    t0 = time.perf_counter()
    _ensure_datasets_exist()
    anom_src = sql_literal_path(ANOMALIES_PARQUET)

    where_clauses = ["z_score >= ?"]
    params: list[Any] = [min_z]
    clean_product = product.strip() if product and product.strip() else None
    if clean_product:
        where_clauses.append("LOWER(description) = LOWER(?)")
        params.append(clean_product)

    where_sql = " AND ".join(where_clauses)

    with duckdb.connect(database=":memory:") as conn:
        count_row = conn.execute(
            f"SELECT COUNT(*) FROM read_parquet('{anom_src}') WHERE {where_sql}",
            params,
        ).fetchone()
        total_anomalies = int(count_row[0]) if count_row else 0

        rows = conn.execute(
            f"""
            SELECT
                invoice_no,
                stock_code,
                description,
                customer_id,
                quantity,
                unit_price,
                line_total,
                CAST(invoice_date AS VARCHAR) AS invoice_date,
                country,
                mean_qty,
                stddev_qty,
                z_score
            FROM read_parquet('{anom_src}')
            WHERE {where_sql}
            ORDER BY z_score DESC, quantity DESC
            LIMIT ?
            """,
            [*params, limit],
        ).fetchall()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    anomalies = [
        AnomalyItem(
            invoice_no=str(r[0]),
            stock_code=str(r[1]),
            description=str(r[2]),
            customer_id=int(r[3]),
            quantity=int(r[4]),
            unit_price=float(r[5]),
            line_total=float(r[6]),
            invoice_date=str(r[7]),
            country=str(r[8]),
            mean_qty=float(r[9]),
            stddev_qty=float(r[10]),
            z_score=float(r[11]),
        )
        for r in rows
    ]

    logger.info(
        "GET /api/anomalies min_z=%.2f product=%r total=%d returned=%d in %.2f ms",
        min_z,
        clean_product,
        total_anomalies,
        len(anomalies),
        elapsed_ms,
    )
    return AnomaliesResponse(
        total_anomalies=total_anomalies,
        min_z_filter=min_z,
        product_filter=clean_product,
        anomalies=anomalies,
        query_time_ms=round(elapsed_ms, 2),
    )


@app.get("/", include_in_schema=False)
async def serve_dashboard() -> FileResponse:
    """Serve the single-file Tailwind + Chart.js dashboard.

    Time complexity: O(1). Space complexity: O(1) streamed file response.
    """
    if not STATIC_INDEX.exists():
        raise HTTPException(
            status_code=404, detail="Dashboard static/index.html not found"
        )
    return FileResponse(STATIC_INDEX)


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Return service and Parquet artifact readiness status.

    Time complexity: O(1). Space complexity: O(1).
    """
    return HealthResponse(
        status="ok",
        clean_parquet_ready=CLEAN_PARQUET.exists(),
        rules_parquet_ready=RULES_PARQUET.exists(),
        anomalies_parquet_ready=ANOMALIES_PARQUET.exists(),
        insights_parquet_ready=all(
            p.exists()
            for p in (
                TOP_ITEMS_PARQUET,
                BASKET_DISTRIBUTION_PARQUET,
                COOCCURRENCE_PARQUET,
            )
        ),
        ml_parquet_ready=all(
            p.exists()
            for p in (
                CUSTOMER_SEGMENTS_PARQUET,
                CLUSTER_PROFILES_PARQUET,
                CLUSTER_METRICS_PARQUET,
            )
        ),
    )


@app.get("/api/metrics", response_model=MetricsResponse)
async def get_metrics() -> MetricsResponse:
    """Return aggregate KPIs, top products, and catalog selector options.

    Offloads blocking DuckDB Parquet I/O to a worker thread via ``asyncio.to_thread``.
    Time complexity: O(N + R + A). Space complexity: O(P).
    """
    return await asyncio.to_thread(_query_metrics_sync)


@app.get("/api/recommendations", response_model=RecommendationsResponse)
async def get_recommendations(
    product: str = Query(
        ..., min_length=1, description="Antecedent product description"
    ),
    limit: int = Query(default=10, ge=1, le=50, description="Max rules to return"),
) -> RecommendationsResponse:
    """Return top market-basket recommendations ranked by Lift and Confidence.

    Offloads DuckDB Parquet query execution via ``asyncio.to_thread``.
    Time complexity: O(R log K). Space complexity: O(K).
    """
    return await asyncio.to_thread(_query_recommendations_sync, product, limit)


@app.get("/api/anomalies", response_model=AnomaliesResponse)
async def get_anomalies(
    limit: int = Query(default=50, ge=1, le=500, description="Max anomalies to return"),
    min_z: float = Query(default=3.0, ge=0.0, description="Minimum Z-score filter"),
    product: str | None = Query(default=None, description="Optional product filter"),
) -> AnomaliesResponse:
    """Return anomalous bulk-order transactions exceeding Z-score threshold.

    Offloads DuckDB Parquet query execution via ``asyncio.to_thread``.
    Time complexity: O(A log K). Space complexity: O(K).
    """
    return await asyncio.to_thread(_query_anomalies_sync, limit, min_z, product)


def _query_support_confidence_sync() -> SupportConfidenceResponse:
    """Query association rules for the Support vs Confidence bubble chart.

    SQL Optimization Notes:
    - **Zero-copy Parquet scan & projection pushdown**: Reads only the five
      rule columns needed for plotting from Snappy row groups.
    - **Sort in engine**: Orders by Lift descending in DuckDB before serializing.

    Time complexity: O(R log R) for R association rules.
    Space complexity: O(R).
    """
    t0 = time.perf_counter()
    _ensure_files_exist((RULES_PARQUET,))
    rules_src = sql_literal_path(RULES_PARQUET)

    with duckdb.connect(database=":memory:") as conn:
        rows = conn.execute(
            f"""
            SELECT antecedent, consequent, support, confidence, lift
            FROM read_parquet('{rules_src}')
            ORDER BY lift DESC, confidence DESC, pair_count DESC
            """
        ).fetchall()

    points = [
        SupportConfidencePoint(
            antecedent=str(r[0]),
            consequent=str(r[1]),
            support=float(r[2]),
            confidence=float(r[3]),
            lift=float(r[4]),
        )
        for r in rows
    ]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    logger.info(
        "GET /api/insights/support-confidence returned=%d in %.2f ms",
        len(points),
        elapsed_ms,
    )
    return SupportConfidenceResponse(
        total_rules=len(points),
        points=points,
        query_time_ms=round(elapsed_ms, 2),
    )


def _query_item_heatmap_sync() -> ItemHeatmapResponse:
    """Query the long-format top-N item co-occurrence / Lift matrix.

    SQL Optimization Notes:
    - **Zero-copy Parquet scan**: Reads only the precomputed 324-cell
      co-occurrence Parquet artifact.
    - **Ordered scan**: Preserves rank ordering so the UI renders the same
      product ordering as the static heatmap.

    Time complexity: O(N^2 log N) sorting N^2 cells for N top items.
    Space complexity: O(N^2).
    """
    t0 = time.perf_counter()
    _ensure_files_exist((COOCCURRENCE_PARQUET,))
    src = sql_literal_path(COOCCURRENCE_PARQUET)

    with duckdb.connect(database=":memory:") as conn:
        rows = conn.execute(
            f"""
            SELECT
                antecedent,
                consequent,
                co_count,
                support,
                confidence,
                lift
            FROM read_parquet('{src}')
            ORDER BY antecedent_rank ASC, consequent_rank ASC
            """
        ).fetchall()

    products: list[str] = []
    seen: set[str] = set()
    cells: list[HeatmapCell] = []
    for r in rows:
        antecedent = str(r[0])
        if antecedent not in seen:
            seen.add(antecedent)
            products.append(antecedent)
        cells.append(
            HeatmapCell(
                antecedent=antecedent,
                consequent=str(r[1]),
                co_count=int(r[2]),
                support=float(r[3]),
                confidence=float(r[4]),
                lift=float(r[5]),
            )
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    logger.info(
        "GET /api/insights/item-heatmap products=%d cells=%d in %.2f ms",
        len(products),
        len(cells),
        elapsed_ms,
    )
    return ItemHeatmapResponse(
        products=products,
        cells=cells,
        query_time_ms=round(elapsed_ms, 2),
    )


def _query_basket_insights_sync() -> BasketInsightsResponse:
    """Query basket-size distribution and top-item breakdown Parquet artifacts.

    SQL Optimization Notes:
    - **Zero-copy Parquet scan**: Reads pre-aggregated Snappy Parquet tables
      (never the raw 423k transaction rows) for low-latency serving.

    Time complexity: O(B + P log P) for B basket buckets and P top products.
    Space complexity: O(B + P).
    """
    t0 = time.perf_counter()
    _ensure_files_exist((BASKET_DISTRIBUTION_PARQUET, TOP_ITEMS_PARQUET))

    dist_src = sql_literal_path(BASKET_DISTRIBUTION_PARQUET)
    items_src = sql_literal_path(TOP_ITEMS_PARQUET)

    with duckdb.connect(database=":memory:") as conn:
        dist_rows = conn.execute(
            f"""
            SELECT basket_size, invoice_count, invoice_share, avg_basket_value
            FROM read_parquet('{dist_src}')
            ORDER BY basket_size ASC
            """
        ).fetchall()
        item_rows = conn.execute(
            f"""
            SELECT
                description,
                stock_code,
                order_lines,
                total_units,
                total_revenue,
                basket_count,
                basket_penetration
            FROM read_parquet('{items_src}')
            ORDER BY total_revenue DESC, total_units DESC, description ASC
            """
        ).fetchall()

    distribution = [
        BasketSizePoint(
            basket_size=int(r[0]),
            invoice_count=int(r[1]),
            invoice_share=float(r[2]),
            avg_basket_value=float(r[3]),
        )
        for r in dist_rows
    ]
    top_items = [
        TopItemBreakdown(
            description=str(r[0]),
            stock_code=str(r[1]),
            order_lines=int(r[2]),
            total_units=int(r[3]),
            total_revenue=float(r[4]),
            basket_count=int(r[5]),
            basket_penetration=float(r[6]),
        )
        for r in item_rows
    ]

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    logger.info(
        "GET /api/insights/baskets buckets=%d items=%d in %.2f ms",
        len(distribution),
        len(top_items),
        elapsed_ms,
    )
    return BasketInsightsResponse(
        distribution=distribution,
        top_items=top_items,
        query_time_ms=round(elapsed_ms, 2),
    )


def _query_segments_sync() -> SegmentsResponse:
    """Query K-Means customer segments, PCA coordinates, and cluster profiles.

    SQL Optimization Notes:
    - **Zero-copy Parquet scan**: Reads precomputed segment/profile/metrics
      Parquet artifacts without rescanning clean transactions.
    - **Zero-division guard**: ``COALESCE(..., 0.0)`` protects missing best-k
      silhouette fallback on degenerate empty runs.

    Time complexity: O(C log C + K) for C customers and K clusters.
    Space complexity: O(C + K).
    """
    t0 = time.perf_counter()
    _ensure_files_exist(
        (CUSTOMER_SEGMENTS_PARQUET, CLUSTER_PROFILES_PARQUET, CLUSTER_METRICS_PARQUET),
        label="Segmentation Parquet artifacts",
    )
    segments_src = sql_literal_path(CUSTOMER_SEGMENTS_PARQUET)
    profiles_src = sql_literal_path(CLUSTER_PROFILES_PARQUET)
    metrics_src = sql_literal_path(CLUSTER_METRICS_PARQUET)

    with duckdb.connect(database=":memory:") as conn:
        profile_rows = conn.execute(
            f"""
            SELECT
                cluster,
                customer_count,
                customer_share,
                recency_days,
                frequency,
                monetary,
                avg_basket_value,
                avg_basket_size,
                distinct_products,
                total_units,
                avg_unit_price
            FROM read_parquet('{profiles_src}')
            ORDER BY cluster ASC
            """
        ).fetchall()
        segment_rows = conn.execute(
            f"""
            SELECT
                customer_id,
                cluster,
                pca_x,
                pca_y,
                recency_days,
                frequency,
                monetary,
                avg_basket_size
            FROM read_parquet('{segments_src}')
            ORDER BY cluster ASC, customer_id ASC
            """
        ).fetchall()
        best_row = conn.execute(
            f"""
            SELECT k, silhouette
            FROM read_parquet('{metrics_src}')
            WHERE is_best = TRUE
            ORDER BY k ASC
            LIMIT 1
            """
        ).fetchone()

    clusters = [
        ClusterProfileMetric(
            cluster=int(r[0]),
            customer_count=int(r[1]),
            customer_share=float(r[2]),
            recency_days=float(r[3]),
            frequency=float(r[4]),
            monetary=float(r[5]),
            avg_basket_value=float(r[6]),
            avg_basket_size=float(r[7]),
            distinct_products=float(r[8]),
            total_units=float(r[9]),
            avg_unit_price=float(r[10]),
        )
        for r in profile_rows
    ]
    points = [
        CustomerSegmentPoint(
            customer_id=int(r[0]),
            cluster=int(r[1]),
            pca_x=float(r[2]),
            pca_y=float(r[3]),
            recency_days=float(r[4]),
            frequency=float(r[5]),
            monetary=float(r[6]),
            avg_basket_size=float(r[7]),
        )
        for r in segment_rows
    ]

    best_k = int(best_row[0]) if best_row else (clusters[0].cluster if clusters else 0)
    best_silhouette = float(best_row[1]) if best_row else 0.0
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    logger.info(
        "GET /api/segments customers=%d clusters=%d best_k=%d in %.2f ms",
        len(points),
        len(clusters),
        best_k,
        elapsed_ms,
    )
    return SegmentsResponse(
        n_customers=len(points),
        best_k=best_k,
        best_silhouette=round(best_silhouette, 6),
        clusters=clusters,
        points=points,
        query_time_ms=round(elapsed_ms, 2),
    )


def _query_ml_diagnostics_sync() -> MlDiagnosticsResponse:
    """Query K-Means elbow/silhouette metrics and list generated chart URLs.

    SQL Optimization Notes:
    - **Zero-copy Parquet scan**: Reads the tiny cluster metrics Parquet table
      (<=10 rows) directly.

    Time complexity: O(K) for K candidate cluster counts + O(F) chart file listing.
    Space complexity: O(K + F).
    """
    t0 = time.perf_counter()
    _ensure_files_exist(
        (CLUSTER_METRICS_PARQUET,), label="ML diagnostics Parquet artifact"
    )
    metrics_src = sql_literal_path(CLUSTER_METRICS_PARQUET)

    with duckdb.connect(database=":memory:") as conn:
        metric_rows = conn.execute(
            f"""
            SELECT k, inertia, silhouette, is_best
            FROM read_parquet('{metrics_src}')
            ORDER BY k ASC
            """
        ).fetchall()

    metrics = [
        ClusterMetricPoint(
            k=int(r[0]),
            inertia=float(r[1]),
            silhouette=float(r[2]),
            is_best=bool(r[3]),
        )
        for r in metric_rows
    ]
    best_row = next((m for m in metrics if m.is_best), None)
    best_k = best_row.k if best_row else (metrics[0].k if metrics else 0)
    charts = (
        [f"/outputs/{path.name}" for path in sorted(OUTPUTS_DIR.glob("*.png"))]
        if OUTPUTS_DIR.exists()
        else []
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    logger.info(
        "GET /api/ml/diagnostics best_k=%d metrics=%d charts=%d in %.2f ms",
        best_k,
        len(metrics),
        len(charts),
        elapsed_ms,
    )
    return MlDiagnosticsResponse(
        best_k=best_k,
        metrics=metrics,
        charts=charts,
        query_time_ms=round(elapsed_ms, 2),
    )


@app.get("/api/insights/support-confidence", response_model=SupportConfidenceResponse)
async def get_support_confidence() -> SupportConfidenceResponse:
    """Return association rule points for the Support vs Confidence bubble chart.

    Offloads blocking DuckDB Parquet I/O via ``asyncio.to_thread``.
    Time complexity: O(R log R). Space complexity: O(R).
    """
    return await asyncio.to_thread(_query_support_confidence_sync)


@app.get("/api/insights/item-heatmap", response_model=ItemHeatmapResponse)
async def get_item_heatmap() -> ItemHeatmapResponse:
    """Return the top-N item co-occurrence / Lift matrix for heatmap rendering.

    Offloads blocking DuckDB Parquet I/O via ``asyncio.to_thread``.
    Time complexity: O(N^2 log N). Space complexity: O(N^2).
    """
    return await asyncio.to_thread(_query_item_heatmap_sync)


@app.get("/api/insights/baskets", response_model=BasketInsightsResponse)
async def get_basket_insights() -> BasketInsightsResponse:
    """Return basket-size distribution and top-selling item breakdown.

    Offloads blocking DuckDB Parquet I/O via ``asyncio.to_thread``.
    Time complexity: O(B + P log P). Space complexity: O(B + P).
    """
    return await asyncio.to_thread(_query_basket_insights_sync)


@app.get("/api/segments", response_model=SegmentsResponse)
async def get_segments() -> SegmentsResponse:
    """Return K-Means customer segments, PCA points, and cluster profiles.

    Offloads blocking DuckDB Parquet I/O via ``asyncio.to_thread``.
    Time complexity: O(C log C). Space complexity: O(C).
    """
    return await asyncio.to_thread(_query_segments_sync)


@app.get("/api/ml/diagnostics", response_model=MlDiagnosticsResponse)
async def get_ml_diagnostics() -> MlDiagnosticsResponse:
    """Return K-Means elbow/silhouette diagnostics and chart gallery URLs.

    Offloads blocking DuckDB Parquet I/O via ``asyncio.to_thread``.
    Time complexity: O(K + F). Space complexity: O(K + F).
    """
    return await asyncio.to_thread(_query_ml_diagnostics_sync)
