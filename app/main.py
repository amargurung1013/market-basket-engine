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
from pydantic import BaseModel, ConfigDict, Field

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
STATIC_INDEX = BASE_DIR / "static" / "index.html"

CLEAN_PARQUET = DATA_DIR / "clean_transactions.parquet"
RULES_PARQUET = DATA_DIR / "association_rules.parquet"
ANOMALIES_PARQUET = DATA_DIR / "anomalies.parquet"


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


app = FastAPI(
    title="High-Throughput E-Commerce Market Basket & Anomaly Mining Engine",
    version="1.0.0",
    description="Polars Lazy ETL + DuckDB Zero-Copy Parquet Analytics + FastAPI Showcase",
)


def _sql_path(path: Path) -> str:
    """Return a single-quote-escaped POSIX path for DuckDB ``read_parquet``.

    Time complexity: O(L). Space complexity: O(L).
    """
    return path.resolve().as_posix().replace("'", "''")


def _ensure_datasets_exist() -> None:
    """Verify all required Parquet datasets exist before querying.

    Time complexity: O(1). Space complexity: O(1).
    """
    missing = [
        str(p)
        for p in (CLEAN_PARQUET, RULES_PARQUET, ANOMALIES_PARQUET)
        if not p.exists()
    ]
    if missing:
        raise HTTPException(
            status_code=404,
            detail=f"Analytical Parquet datasets missing: {', '.join(missing)}",
        )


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

    clean_src = _sql_path(CLEAN_PARQUET)
    rules_src = _sql_path(RULES_PARQUET)
    anom_src = _sql_path(ANOMALIES_PARQUET)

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
    rules_src = _sql_path(RULES_PARQUET)
    normalized_product = product.strip()
    if not normalized_product:
        raise HTTPException(status_code=422, detail="Query parameter 'product' must not be blank")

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
        product=recommendations[0].antecedent if recommendations else normalized_product,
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
    anom_src = _sql_path(ANOMALIES_PARQUET)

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
        raise HTTPException(status_code=404, detail="Dashboard static/index.html not found")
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
    product: str = Query(..., min_length=1, description="Antecedent product description"),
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
