"""DuckDB zero-copy basket analytics for retail visualizations.

Produces three Snappy Parquet artifacts directly from
``data/clean_transactions.parquet`` without materializing Python/pandas objects:
1. Top-item revenue/unit breakdown with basket penetration.
2. Basket-size distribution with invoice share and average basket value.
3. Top-N item co-occurrence / Lift matrix in long format for heatmaps.

Every divide-by-zero denominator is protected with ``NULLIF(..., 0.0)``.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import duckdb

from config import (
    BASKET_DISTRIBUTION_PARQUET,
    COOCCURRENCE_PARQUET,
    DEFAULT_CLEAN_PARQUET_PATH,
    TOP_ITEMS_PARQUET,
    configure_logging,
    sql_literal_path,
)

logger = logging.getLogger(__name__)


def compute_top_items(
    clean_parquet_path: Path = DEFAULT_CLEAN_PARQUET_PATH,
    output_parquet_path: Path = TOP_ITEMS_PARQUET,
    limit: int = 20,
) -> dict[str, float | int]:
    """Aggregate top SKUs by revenue with units, orders, and basket penetration.

    SQL Optimization Notes:
    - **Zero-copy Parquet scan & projection pushdown**: DuckDB reads only
      ``description``, ``stock_code``, ``invoice_no``, ``quantity``, and
      ``line_total`` columns from Snappy row groups.
    - **Single hash aggregation**: Groups by SKU and computes all metrics in one
      vectorized pass, then uses a top-N heap sort for ``ORDER BY ... LIMIT``.
    - **Zero-division guard**: ``NULLIF(CAST(n_baskets AS DOUBLE), 0.0)``
      protects basket penetration.
    - **Direct Snappy Parquet sink**: ``COPY (...) TO ...`` streams output
      directly to disk.

    Time complexity: O(N + P log K) where N = rows, P = distinct products, K = limit.
    Space complexity: O(P) aggregate hash table.
    """
    t0 = time.perf_counter()
    if not clean_parquet_path.exists():
        raise FileNotFoundError(
            f"Clean Parquet dataset not found: {clean_parquet_path}"
        )
    if limit < 1:
        raise ValueError("limit must be >= 1")

    output_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    src = sql_literal_path(clean_parquet_path)
    dst = sql_literal_path(output_parquet_path)

    query = f"""
    COPY (
        WITH item_stats AS (
            SELECT
                description,
                MIN(stock_code) AS stock_code,
                COUNT(*) AS order_lines,
                SUM(quantity) AS total_units,
                ROUND(SUM(line_total), 2) AS total_revenue,
                COUNT(DISTINCT invoice_no) AS basket_count
            FROM read_parquet('{src}')
            GROUP BY description
        ),
        total_baskets AS (
            SELECT COUNT(DISTINCT invoice_no) AS n_baskets
            FROM read_parquet('{src}')
        )
        SELECT
            s.description,
            s.stock_code,
            s.order_lines,
            s.total_units,
            s.total_revenue,
            s.basket_count,
            ROUND(
                CAST(s.basket_count AS DOUBLE)
                / NULLIF(CAST(t.n_baskets AS DOUBLE), 0.0),
                6
            ) AS basket_penetration
        FROM item_stats AS s
        CROSS JOIN total_baskets AS t
        ORDER BY s.total_revenue DESC, s.total_units DESC, s.description ASC
        LIMIT {int(limit)}
    ) TO '{dst}' (FORMAT PARQUET, COMPRESSION 'SNAPPY')
    """

    with duckdb.connect(database=":memory:") as conn:
        conn.execute(query)
        summary = conn.execute(
            f"SELECT COUNT(*), COALESCE(SUM(total_units), 0) FROM read_parquet('{dst}')"
        ).fetchone()

    item_count = int(summary[0]) if summary else 0
    total_units = int(summary[1]) if summary else 0
    elapsed = time.perf_counter() - t0
    logger.info(
        "Computed top items -> %s: items=%d, units=%d in %.3fs",
        output_parquet_path,
        item_count,
        total_units,
        elapsed,
    )
    return {
        "top_item_count": item_count,
        "top_item_units": total_units,
        "top_items_seconds": round(elapsed, 4),
    }


def compute_basket_size_distribution(
    clean_parquet_path: Path = DEFAULT_CLEAN_PARQUET_PATH,
    output_parquet_path: Path = BASKET_DISTRIBUTION_PARQUET,
) -> dict[str, float | int]:
    """Compute invoice-level basket size histogram and average basket value.

    SQL Optimization Notes:
    - **Zero-copy Parquet scan & column pruning**: Reads only ``invoice_no``,
      ``description``, and ``line_total``.
    - **Two-level hash aggregation**: First computes per-invoice basket size and
      value, then aggregates by basket size; DuckDB pushes the plan efficiently
      without Python round-trips.
    - **Zero-division guard**: ``NULLIF(CAST(total_invoices AS DOUBLE), 0.0)``
      guards the invoice share percentage.

    Time complexity: O(N + B) where B = distinct invoices.
    Space complexity: O(B) transient invoice aggregation state.
    """
    t0 = time.perf_counter()
    if not clean_parquet_path.exists():
        raise FileNotFoundError(
            f"Clean Parquet dataset not found: {clean_parquet_path}"
        )

    output_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    src = sql_literal_path(clean_parquet_path)
    dst = sql_literal_path(output_parquet_path)

    query = f"""
    COPY (
        WITH invoice_baskets AS (
            SELECT
                invoice_no,
                COUNT(DISTINCT description) AS basket_size,
                SUM(line_total) AS basket_value
            FROM read_parquet('{src}')
            GROUP BY invoice_no
        ),
        totals AS (
            SELECT COUNT(*) AS n_invoices
            FROM invoice_baskets
        )
        SELECT
            b.basket_size,
            COUNT(*) AS invoice_count,
            ROUND(
                CAST(COUNT(*) AS DOUBLE)
                / NULLIF(CAST(t.n_invoices AS DOUBLE), 0.0),
                6
            ) AS invoice_share,
            ROUND(AVG(b.basket_value), 2) AS avg_basket_value
        FROM invoice_baskets AS b
        CROSS JOIN totals AS t
        GROUP BY b.basket_size, t.n_invoices
        ORDER BY b.basket_size ASC
    ) TO '{dst}' (FORMAT PARQUET, COMPRESSION 'SNAPPY')
    """

    with duckdb.connect(database=":memory:") as conn:
        conn.execute(query)
        summary = conn.execute(
            f"SELECT COUNT(*), COALESCE(SUM(invoice_count), 0) FROM read_parquet('{dst}')"
        ).fetchone()

    bucket_count = int(summary[0]) if summary else 0
    invoice_count = int(summary[1]) if summary else 0
    elapsed = time.perf_counter() - t0
    logger.info(
        "Computed basket size distribution -> %s: buckets=%d, invoices=%d in %.3fs",
        output_parquet_path,
        bucket_count,
        invoice_count,
        elapsed,
    )
    return {
        "basket_bucket_count": bucket_count,
        "distribution_invoice_count": invoice_count,
        "basket_distribution_seconds": round(elapsed, 4),
    }


def compute_item_cooccurrence(
    clean_parquet_path: Path = DEFAULT_CLEAN_PARQUET_PATH,
    output_parquet_path: Path = COOCCURRENCE_PARQUET,
    top_n: int = 18,
) -> dict[str, float | int]:
    """Compute a long-format co-occurrence / Lift matrix for the top-N items.

    SQL Optimization Notes:
    - **Zero-copy Parquet scan + early pruning**: Reads only ``invoice_no`` and
      ``description``; limits pairs to the top-N frequent items *before* the
      self-join via ``INNER JOIN`` against the ranked top-item CTE.
    - **Deduplicated basket CTE**: ``SELECT DISTINCT invoice_no, description``
      prevents line-level duplicates from inflating pair counts.
    - **Anti-reflexive hash self-join + left join back**: Computes distinct-item
      pairs in O(sum(k_i^2)) and fills the diagonal with Lift = 1.0.
    - **Zero-division guards**: Every Support, Confidence, and Lift denominator
      uses ``NULLIF(..., 0.0)``.
    - **Direct Snappy Parquet sink**: Streams 324 matrix cells for N=18 directly
      to disk.

    Time complexity: O(N + sum(k_i^2)) with pair probes restricted to top-N items.
    Space complexity: O(B + N^2) where B = unique (invoice, item) pairs.
    """
    t0 = time.perf_counter()
    if not clean_parquet_path.exists():
        raise FileNotFoundError(
            f"Clean Parquet dataset not found: {clean_parquet_path}"
        )
    if top_n < 2:
        raise ValueError("top_n must be >= 2")

    output_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    src = sql_literal_path(clean_parquet_path)
    dst = sql_literal_path(output_parquet_path)

    query = f"""
    COPY (
        WITH baskets AS (
            SELECT DISTINCT
                invoice_no,
                description
            FROM read_parquet('{src}')
        ),
        total_baskets AS (
            SELECT COUNT(DISTINCT invoice_no) AS n_baskets
            FROM baskets
        ),
        ranked_items AS (
            SELECT
                description,
                COUNT(*) AS item_count,
                ROW_NUMBER() OVER (
                    ORDER BY COUNT(*) DESC, description ASC
                ) AS item_rank
            FROM baskets
            GROUP BY description
        ),
        top_items AS (
            SELECT description, item_count, item_rank
            FROM ranked_items
            WHERE item_rank <= {int(top_n)}
        ),
        pair_counts AS (
            SELECT
                a.description AS antecedent,
                b.description AS consequent,
                COUNT(*) AS pair_count
            FROM baskets AS a
            INNER JOIN baskets AS b
                ON a.invoice_no = b.invoice_no
               AND a.description <> b.description
            INNER JOIN top_items AS ta
                ON a.description = ta.description
            INNER JOIN top_items AS tb
                ON b.description = tb.description
            GROUP BY a.description, b.description
        )
        SELECT
            ta.description AS antecedent,
            tb.description AS consequent,
            ta.item_rank AS antecedent_rank,
            tb.item_rank AS consequent_rank,
            ta.item_count AS antecedent_count,
            tb.item_count AS consequent_count,
            CASE
                WHEN ta.description = tb.description THEN ta.item_count
                ELSE COALESCE(p.pair_count, 0)
            END AS co_count,
            CASE
                WHEN ta.description = tb.description THEN ROUND(
                    CAST(ta.item_count AS DOUBLE)
                    / NULLIF(CAST(tot.n_baskets AS DOUBLE), 0.0),
                    6
                )
                ELSE ROUND(
                    CAST(COALESCE(p.pair_count, 0) AS DOUBLE)
                    / NULLIF(CAST(tot.n_baskets AS DOUBLE), 0.0),
                    6
                )
            END AS support,
            CASE
                WHEN ta.description = tb.description THEN 1.0
                ELSE ROUND(
                    CAST(COALESCE(p.pair_count, 0) AS DOUBLE)
                    / NULLIF(CAST(ta.item_count AS DOUBLE), 0.0),
                    6
                )
            END AS confidence,
            CASE
                WHEN ta.description = tb.description THEN 1.0
                ELSE ROUND(
                    (
                        CAST(COALESCE(p.pair_count, 0) AS DOUBLE)
                        / NULLIF(CAST(ta.item_count AS DOUBLE), 0.0)
                    ) / NULLIF(
                        CAST(tb.item_count AS DOUBLE)
                        / NULLIF(CAST(tot.n_baskets AS DOUBLE), 0.0),
                        0.0
                    ),
                    6
                )
            END AS lift
        FROM top_items AS ta
        CROSS JOIN top_items AS tb
        CROSS JOIN total_baskets AS tot
        LEFT JOIN pair_counts AS p
            ON ta.description = p.antecedent
           AND tb.description = p.consequent
        ORDER BY ta.item_rank ASC, tb.item_rank ASC
    ) TO '{dst}' (FORMAT PARQUET, COMPRESSION 'SNAPPY')
    """

    with duckdb.connect(database=":memory:") as conn:
        conn.execute(query)
        summary = conn.execute(
            f"SELECT COUNT(*), COUNT(DISTINCT antecedent), COALESCE(MAX(lift), 0.0) "
            f"FROM read_parquet('{dst}')"
        ).fetchone()

    cell_count = int(summary[0]) if summary else 0
    item_count = int(summary[1]) if summary else 0
    max_lift = float(summary[2]) if summary else 0.0
    elapsed = time.perf_counter() - t0
    logger.info(
        "Computed top-%d co-occurrence matrix -> %s: cells=%d, items=%d, max_lift=%.4f in %.3fs",
        top_n,
        output_parquet_path,
        cell_count,
        item_count,
        max_lift,
        elapsed,
    )
    return {
        "cooccurrence_cell_count": cell_count,
        "cooccurrence_item_count": item_count,
        "cooccurrence_max_lift": round(max_lift, 4),
        "cooccurrence_seconds": round(elapsed, 4),
    }


def run_basket_analytics(
    clean_parquet_path: Path = DEFAULT_CLEAN_PARQUET_PATH,
    top_items_parquet_path: Path = TOP_ITEMS_PARQUET,
    basket_distribution_parquet_path: Path = BASKET_DISTRIBUTION_PARQUET,
    cooccurrence_parquet_path: Path = COOCCURRENCE_PARQUET,
    top_n: int = 18,
) -> dict[str, float | int]:
    """Run all basket distribution, top-item, and co-occurrence SQL analytics.

    Time complexity: O(N + sum(k_i^2)) dominated by the co-occurrence self-join.
    Space complexity: O(N) transient DuckDB vectorized buffers.
    """
    t0 = time.perf_counter()
    top_stats = compute_top_items(clean_parquet_path, top_items_parquet_path)
    dist_stats = compute_basket_size_distribution(
        clean_parquet_path, basket_distribution_parquet_path
    )
    cooc_stats = compute_item_cooccurrence(
        clean_parquet_path, cooccurrence_parquet_path, top_n=top_n
    )
    elapsed = time.perf_counter() - t0
    logger.info("Basket analytics finished all stages in %.3fs", elapsed)
    return {
        **top_stats,
        **dist_stats,
        **cooc_stats,
        "analytics_total_seconds": round(elapsed, 4),
    }


if __name__ == "__main__":
    configure_logging()
    run_basket_analytics()
