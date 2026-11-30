"""DuckDB zero-copy analytical mining engine over Snappy Parquet datasets.

Executes direct SQL analytics against ``data/clean_transactions.parquet`` without
materializing intermediate Python objects, persisting association rules
(Support, Confidence, Lift) and Z-score bulk-order anomalies to Snappy-compressed
Parquet files.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import duckdb

logger = logging.getLogger(__name__)

DEFAULT_CLEAN_PARQUET = Path("data/clean_transactions.parquet")
DEFAULT_RULES_PARQUET = Path("data/association_rules.parquet")
DEFAULT_ANOMALIES_PARQUET = Path("data/anomalies.parquet")


def _sql_literal_path(path: Path) -> str:
    """Escape a filesystem path for safe embedding in DuckDB COPY/read_parquet SQL.

    Time complexity: O(L) where L is path length.
    Space complexity: O(L).
    """
    return path.resolve().as_posix().replace("'", "''")


def mine_association_rules(
    clean_parquet_path: Path = DEFAULT_CLEAN_PARQUET,
    rules_parquet_path: Path = DEFAULT_RULES_PARQUET,
    min_pair_count: int = 25,
) -> dict[str, float | int]:
    """Compute Support, Confidence, and Lift association rules via DuckDB self-join.

    SQL Optimization Notes:
    - **Zero-copy Parquet scan & column pruning**: ``read_parquet`` decodes only
      ``invoice_no`` and ``description`` columns directly from Snappy row groups.
    - **Deduplicated basket CTE**: ``SELECT DISTINCT invoice_no, description``
      shrinks join cardinality before the self-join.
    - **Anti-reflexive hash self-join**: Joins ``baskets a`` to ``baskets b`` on
      ``a.invoice_no = b.invoice_no AND a.description <> b.description`` and pushes
      ``HAVING COUNT(*) >= min_pair_count`` before metric computation.
    - **Zero-division guards**: Every denominator uses ``NULLIF(..., 0.0)`` to
      prevent runtime division-by-zero errors on degenerate subsets.
    - **Direct Parquet sink**: ``COPY (...) TO ... (FORMAT PARQUET, COMPRESSION 'SNAPPY')``
      streams results directly from DuckDB's vectorized execution engine to disk.

    Time complexity: O(N + sum(k_i^2)) where k_i is distinct items in basket i.
    Space complexity: O(B + P) where B is unique (invoice, item) pairs and P is unique item pairs.
    """
    t0 = time.perf_counter()
    if not clean_parquet_path.exists():
        raise FileNotFoundError(f"Clean Parquet dataset not found: {clean_parquet_path}")

    rules_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    src = _sql_literal_path(clean_parquet_path)
    dst = _sql_literal_path(rules_parquet_path)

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
        item_counts AS (
            SELECT
                description,
                COUNT(*) AS item_count
            FROM baskets
            GROUP BY description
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
            GROUP BY a.description, b.description
            HAVING COUNT(*) >= {int(min_pair_count)}
        )
        SELECT
            p.antecedent,
            p.consequent,
            ia.item_count AS antecedent_count,
            ib.item_count AS consequent_count,
            p.pair_count,
            tb.n_baskets AS total_baskets,
            ROUND(
                CAST(p.pair_count AS DOUBLE) / NULLIF(CAST(tb.n_baskets AS DOUBLE), 0.0),
                6
            ) AS support,
            ROUND(
                CAST(p.pair_count AS DOUBLE) / NULLIF(CAST(ia.item_count AS DOUBLE), 0.0),
                6
            ) AS confidence,
            ROUND(
                (
                    CAST(p.pair_count AS DOUBLE) / NULLIF(CAST(ia.item_count AS DOUBLE), 0.0)
                ) / NULLIF(
                    CAST(ib.item_count AS DOUBLE) / NULLIF(CAST(tb.n_baskets AS DOUBLE), 0.0),
                    0.0
                ),
                6
            ) AS lift
        FROM pair_counts AS p
        CROSS JOIN total_baskets AS tb
        INNER JOIN item_counts AS ia
            ON p.antecedent = ia.description
        INNER JOIN item_counts AS ib
            ON p.consequent = ib.description
        ORDER BY lift DESC, confidence DESC, pair_count DESC
    ) TO '{dst}' (FORMAT PARQUET, COMPRESSION 'SNAPPY')
    """

    with duckdb.connect(database=":memory:") as conn:
        conn.execute(query)
        summary = conn.execute(
            f"SELECT COUNT(*), COALESCE(MAX(lift), 0.0) FROM read_parquet('{dst}')"
        ).fetchone()

    rule_count = int(summary[0]) if summary else 0
    max_lift = float(summary[1]) if summary else 0.0
    elapsed = time.perf_counter() - t0

    logger.info(
        "Mined association rules -> %s: rules=%d, max_lift=%.4f in %.3fs",
        rules_parquet_path,
        rule_count,
        max_lift,
        elapsed,
    )
    return {
        "rule_count": rule_count,
        "max_lift": round(max_lift, 4),
        "mining_seconds": round(elapsed, 4),
    }


def detect_bulk_anomalies(
    clean_parquet_path: Path = DEFAULT_CLEAN_PARQUET,
    anomalies_parquet_path: Path = DEFAULT_ANOMALIES_PARQUET,
    z_threshold: float = 3.0,
) -> dict[str, float | int]:
    """Detect per-product quantity anomalies (Z-score > threshold) via SQL window functions.

    SQL Optimization Notes:
    - **Zero-copy Parquet scan**: Streams directly from ``read_parquet`` without
      intermediate Python buffers.
    - **Single-pass partitioned windowing**: Computes both ``AVG(quantity)`` and
      ``STDDEV_SAMP(quantity)`` in a single ``OVER (PARTITION BY description)``
      window operator, avoiding an extra self-join against per-product aggregates.
    - **Zero-division guard**: Uses ``NULLIF(stddev_qty, 0.0)`` so constant-quantity
      products produce ``NULL`` Z-score and are safely excluded by ``z_score > 3.0``.
    - **Direct Snappy Parquet sink**: Writes filtered anomalies sorted by descending
      Z-score directly from DuckDB to Parquet.

    Time complexity: O(N log(N / P)) per product partition via vectorized window evaluation.
    Space complexity: O(N) peak partition buffer during windowing; O(A) output where A << N.
    """
    t0 = time.perf_counter()
    if not clean_parquet_path.exists():
        raise FileNotFoundError(f"Clean Parquet dataset not found: {clean_parquet_path}")

    anomalies_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    src = _sql_literal_path(clean_parquet_path)
    dst = _sql_literal_path(anomalies_parquet_path)

    query = f"""
    COPY (
        WITH product_stats AS (
            SELECT
                invoice_no,
                stock_code,
                description,
                customer_id,
                quantity,
                unit_price,
                line_total,
                invoice_date,
                country,
                AVG(CAST(quantity AS DOUBLE)) OVER (PARTITION BY description) AS mean_qty,
                STDDEV_SAMP(CAST(quantity AS DOUBLE)) OVER (PARTITION BY description) AS stddev_qty
            FROM read_parquet('{src}')
        ),
        scored AS (
            SELECT
                invoice_no,
                stock_code,
                description,
                customer_id,
                quantity,
                unit_price,
                line_total,
                invoice_date,
                country,
                mean_qty,
                stddev_qty,
                (CAST(quantity AS DOUBLE) - mean_qty) / NULLIF(stddev_qty, 0.0) AS z_score
            FROM product_stats
        )
        SELECT
            invoice_no,
            stock_code,
            description,
            customer_id,
            quantity,
            unit_price,
            line_total,
            invoice_date,
            country,
            ROUND(mean_qty, 4) AS mean_qty,
            ROUND(stddev_qty, 4) AS stddev_qty,
            ROUND(z_score, 4) AS z_score
        FROM scored
        WHERE z_score > {float(z_threshold)}
        ORDER BY z_score DESC, quantity DESC
    ) TO '{dst}' (FORMAT PARQUET, COMPRESSION 'SNAPPY')
    """

    with duckdb.connect(database=":memory:") as conn:
        conn.execute(query)
        summary = conn.execute(
            f"SELECT COUNT(*), COALESCE(MAX(z_score), 0.0) FROM read_parquet('{dst}')"
        ).fetchone()

    anomaly_count = int(summary[0]) if summary else 0
    max_z = float(summary[1]) if summary else 0.0
    elapsed = time.perf_counter() - t0

    logger.info(
        "Detected bulk anomalies -> %s: anomalies=%d (z > %.1f), max_z=%.4f in %.3fs",
        anomalies_parquet_path,
        anomaly_count,
        z_threshold,
        max_z,
        elapsed,
    )
    return {
        "anomaly_count": anomaly_count,
        "max_z_score": round(max_z, 4),
        "anomaly_seconds": round(elapsed, 4),
    }


def run_mining_engine(
    clean_parquet_path: Path = DEFAULT_CLEAN_PARQUET,
    rules_parquet_path: Path = DEFAULT_RULES_PARQUET,
    anomalies_parquet_path: Path = DEFAULT_ANOMALIES_PARQUET,
) -> dict[str, float | int]:
    """Run both DuckDB market basket mining and bulk-order anomaly detection.

    Time complexity: Dominated by O(N + sum(k_i^2)) self-join + O(N) window pass.
    Space complexity: O(N) transient DuckDB vectorized execution buffers.
    """
    t0 = time.perf_counter()
    rules_stats = mine_association_rules(
        clean_parquet_path=clean_parquet_path,
        rules_parquet_path=rules_parquet_path,
    )
    anomaly_stats = detect_bulk_anomalies(
        clean_parquet_path=clean_parquet_path,
        anomalies_parquet_path=anomalies_parquet_path,
    )
    total_elapsed = time.perf_counter() - t0
    logger.info("Mining engine finished all stages in %.3fs", total_elapsed)

    return {
        **rules_stats,
        **anomaly_stats,
        "total_mining_seconds": round(total_elapsed, 4),
    }


def _configure_logging() -> None:
    """Configure structured module logging.

    Time complexity: O(1). Space complexity: O(1).
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


if __name__ == "__main__":
    _configure_logging()
    run_mining_engine()
