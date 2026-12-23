"""Shared project paths, dataset constants, SQL helpers, and logging setup.

Centralizing these values prevents path and helper duplication across the ETL,
mining, analytics, ML, plotting, and API modules.

Space complexity: O(1) module constants.
"""

from __future__ import annotations

import logging
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"
STATIC_DIR = BASE_DIR / "static"

DEFAULT_RAW_CSV_PATH = DATA_DIR / "raw_retail.csv"
DEFAULT_CLEAN_PARQUET_PATH = DATA_DIR / "clean_transactions.parquet"
DEFAULT_RULES_PARQUET = DATA_DIR / "association_rules.parquet"
DEFAULT_ANOMALIES_PARQUET = DATA_DIR / "anomalies.parquet"

TOP_ITEMS_PARQUET = DATA_DIR / "top_items.parquet"
BASKET_DISTRIBUTION_PARQUET = DATA_DIR / "basket_size_distribution.parquet"
COOCCURRENCE_PARQUET = DATA_DIR / "item_cooccurrence.parquet"

CUSTOMER_SEGMENTS_PARQUET = DATA_DIR / "customer_segments.parquet"
CLUSTER_PROFILES_PARQUET = DATA_DIR / "cluster_profiles.parquet"
CLUSTER_METRICS_PARQUET = DATA_DIR / "cluster_metrics.parquet"


def sql_literal_path(path: Path) -> str:
    """Escape a filesystem path for safe embedding in DuckDB SQL strings.

    Time complexity: O(L) where L is the resolved path length.
    Space complexity: O(L) for the escaped path string.
    """
    return path.resolve().as_posix().replace("'", "''")


def configure_logging() -> None:
    """Configure standard library structured logging for CLI entry points.

    Time complexity: O(1). Space complexity: O(1).
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
