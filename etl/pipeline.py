"""Synthetic retail dataset generator, UCI Online Retail adapter, and Polars lazy ETL.

Supports two ingestion modes via CLI or library calls:
- ``synthetic`` (default): generates a messy 500,000-row e-commerce CSV
  (``data/raw_retail.csv``) with cancelled invoices, null customer IDs, negative
  quantities, messy casing/whitespace, and injected bulk-order anomalies.
- ``uci``: ingests a UCI Online Retail CSV (``InvoiceNo``, ``StockCode``,
  ``Description``, ``Quantity``, ``InvoiceDate``, ``UnitPrice``, ``CustomerID``,
  ``Country``) into the unified Snappy-compressed Parquet schema.

All transformations use strictly Polars lazy execution primitives.
"""

from __future__ import annotations

import argparse
import csv
import logging
import random
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

import polars as pl

from config import (
    DEFAULT_CLEAN_PARQUET_PATH,
    DEFAULT_RAW_CSV_PATH,
    configure_logging,
)

logger = logging.getLogger(__name__)

DatasetSource = Literal["synthetic", "uci"]

DEFAULT_TARGET_ROWS = 500_000

UCI_COLUMN_MAP: dict[str, str] = {
    "InvoiceNo": "invoice_no",
    "StockCode": "stock_code",
    "Description": "description",
    "Quantity": "quantity",
    "InvoiceDate": "invoice_date",
    "UnitPrice": "unit_price",
    "CustomerID": "customer_id",
    "Country": "country",
}


@dataclass(frozen=True)
class ProductSpec:
    """Immutable catalog specification for a synthetic retail product.

    Space complexity: O(1) per instance.
    """

    stock_code: str
    description: str
    unit_price: float
    base_max_qty: int


AFFINITY_CLUSTERS: tuple[tuple[ProductSpec, ...], ...] = (
    (
        ProductSpec("TECH-101", "USB-C Multiport Hub", 49.99, 4),
        ProductSpec("TECH-102", "Mechanical Keyboard", 119.50, 3),
        ProductSpec("TECH-103", "Ergonomic Wireless Mouse", 59.00, 4),
        ProductSpec("TECH-104", "Monitor Riser Stand", 64.95, 3),
        ProductSpec("TECH-105", "Laptop Sleeve 15-Inch", 29.99, 5),
    ),
    (
        ProductSpec("COFF-201", "Espresso Machine Pro", 349.00, 2),
        ProductSpec("COFF-202", "Artisan Coffee Beans 1kg", 24.50, 6),
        ProductSpec("COFF-203", "Electric Milk Frother", 38.00, 3),
        ProductSpec("COFF-204", "Stainless Tamper 58mm", 32.00, 3),
        ProductSpec("COFF-205", "Double-Wall Espresso Cups", 21.99, 5),
    ),
    (
        ProductSpec("FIT-301", "Non-Slip Yoga Mat", 42.00, 4),
        ProductSpec("FIT-302", "High-Density Foam Roller", 27.50, 4),
        ProductSpec("FIT-303", "Insulated Water Bottle", 22.95, 6),
        ProductSpec("FIT-304", "Resistance Bands Set", 19.99, 5),
        ProductSpec("FIT-305", "Microfiber Gym Towel", 14.50, 6),
    ),
    (
        ProductSpec("OFF-401", "LED Desk Lamp", 45.00, 4),
        ProductSpec("OFF-402", "Hardcover Dot Notebook", 16.00, 8),
        ProductSpec("OFF-403", "Gel Pen Pack 12ct", 12.50, 8),
        ProductSpec("OFF-404", "Acoustic Felt Desk Pad", 34.00, 4),
        ProductSpec("OFF-405", "Cable Management Tray", 26.50, 4),
    ),
    (
        ProductSpec("HOME-501", "Smart Wi-Fi Plug 4-Pack", 36.99, 4),
        ProductSpec("HOME-502", "Warm Ambient Light Strip", 29.50, 5),
        ProductSpec("HOME-503", "Motion Sensor Nightlight", 18.75, 6),
        ProductSpec("HOME-504", "Braided USB-C Cable 2m", 15.99, 7),
    ),
    (
        ProductSpec("KITCH-601", "Pour-Over Glass Carafe", 34.50, 4),
        ProductSpec("KITCH-602", "Digital Kitchen Scale", 28.00, 4),
        ProductSpec("KITCH-603", "Insulated Travel Mug", 25.00, 5),
        ProductSpec("KITCH-604", "Reusable Silicone Bags", 19.50, 6),
    ),
)

ALL_PRODUCTS: tuple[ProductSpec, ...] = tuple(
    item for cluster in AFFINITY_CLUSTERS for item in cluster
)

COUNTRIES: tuple[str, ...] = (
    "United Kingdom",
    "Germany",
    "France",
    "Netherlands",
    "United States",
    "Canada",
    "Australia",
    "Spain",
)


def _messy_text(text: str, rng: random.Random) -> str:
    """Inject realistic casing and whitespace defects into a string value.

    Time complexity: O(L) where L is string length.
    Space complexity: O(L) for the transformed string.
    """
    mode = rng.random()
    if mode < 0.25:
        return f"  {text.lower()}  "
    if mode < 0.45:
        return f" {text.upper()}   "
    if mode < 0.65:
        parts = text.split(" ")
        return "  ".join(parts)
    if mode < 0.80:
        return f"  {text.swapcase()} "
    return text


def generate_synthetic_retail_csv(
    output_path: Path = DEFAULT_RAW_CSV_PATH,
    target_rows: int = DEFAULT_TARGET_ROWS,
    seed: int = 42,
) -> int:
    """Generate a messy synthetic e-commerce retail CSV with injected defects.

    Produces multi-item baskets drawn from co-occurring product clusters, while
    injecting ~5% cancelled invoices ('C' prefix), ~8% null customer IDs, ~3%
    negative/zero quantities, messy casing/whitespace, and ~0.3% extreme bulk
    order anomalies.

    Time complexity: O(N) where N = ``target_rows`` (single linear streaming pass).
    Space complexity: O(1) auxiliary memory beyond buffered CSV I/O and static catalog.
    """
    t0 = time.perf_counter()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    start_dt = datetime(2025, 1, 1, 8, 0, 0)

    rows_written = 0
    invoice_counter = 500_000
    cancelled_count = 0
    null_customer_count = 0
    negative_qty_count = 0
    anomaly_count = 0

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "invoice_no",
                "stock_code",
                "description",
                "quantity",
                "invoice_date",
                "unit_price",
                "customer_id",
                "country",
            ]
        )

        while rows_written < target_rows:
            invoice_counter += 1
            is_cancelled = rng.random() < 0.05
            invoice_no = f"C{invoice_counter}" if is_cancelled else str(invoice_counter)

            has_null_customer = rng.random() < 0.08
            customer_id_str = (
                "" if has_null_customer else str(rng.randint(10_000, 18_500))
            )

            country_raw = _messy_text(rng.choice(COUNTRIES), rng)
            invoice_dt = start_dt + timedelta(
                days=rng.randint(0, 364),
                seconds=rng.randint(0, 43_200),
            )
            invoice_date_str = invoice_dt.strftime("%Y-%m-%d %H:%M:%S")

            cluster = rng.choice(AFFINITY_CLUSTERS)
            basket_size = min(rng.randint(2, 5), target_rows - rows_written)
            primary_take = min(basket_size, len(cluster), rng.randint(2, len(cluster)))
            basket_items = rng.sample(cluster, k=primary_take)

            if len(basket_items) < basket_size:
                remaining_needed = basket_size - len(basket_items)
                existing_codes = {item.stock_code for item in basket_items}
                extras = [p for p in ALL_PRODUCTS if p.stock_code not in existing_codes]
                basket_items.extend(rng.sample(extras, k=remaining_needed))

            for product in basket_items:
                qty = rng.randint(1, product.base_max_qty)

                if is_cancelled:
                    cancelled_count += 1
                    if rng.random() < 0.70:
                        qty = -qty
                elif rng.random() < 0.03:
                    negative_qty_count += 1
                    qty = -rng.randint(1, 5) if rng.random() < 0.85 else 0
                elif not has_null_customer and rng.random() < 0.0032:
                    qty = qty * rng.randint(25, 75)
                    anomaly_count += 1

                if has_null_customer:
                    null_customer_count += 1

                unit_price = round(product.unit_price * rng.uniform(0.95, 1.05), 2)
                desc_raw = _messy_text(product.description, rng)
                stock_raw = (
                    f" {product.stock_code.lower()} "
                    if rng.random() < 0.20
                    else product.stock_code
                )

                writer.writerow(
                    [
                        invoice_no,
                        stock_raw,
                        desc_raw,
                        qty,
                        invoice_date_str,
                        unit_price,
                        customer_id_str,
                        country_raw,
                    ]
                )
                rows_written += 1

    elapsed = time.perf_counter() - t0
    throughput = rows_written / elapsed if elapsed > 0 else 0.0
    logger.info(
        "Generated synthetic CSV %s: rows=%d, cancelled_rows=%d (%.2f%%), "
        "null_customer_rows=%d, non_positive_qty_rows=%d, injected_anomalies=%d "
        "in %.3fs (%.0f rows/s)",
        output_path,
        rows_written,
        cancelled_count,
        (cancelled_count / rows_written) * 100.0 if rows_written else 0.0,
        null_customer_count,
        negative_qty_count,
        anomaly_count,
        elapsed,
        throughput,
    )
    return rows_written


def _normalize_and_filter_lazyframe(
    lf: pl.LazyFrame,
    source: DatasetSource,
) -> pl.LazyFrame:
    """Apply shared string normalization, validity filtering, and metric derivation.

    Polars optimizes this logical plan via predicate pushdown (filtering out
    cancelled invoices, null customers, and invalid quantities/prices prior to
    downstream arithmetic) and vectorized multi-threaded Rust evaluation.

    Time complexity: O(1) plan construction; O(N) upon ``.collect()``.
    Space complexity: O(N_clean) upon materialization.
    """
    return (
        lf.with_columns(
            pl.col("invoice_no")
            .str.strip_chars()
            .str.to_uppercase()
            .alias("invoice_no"),
            pl.col("stock_code")
            .str.strip_chars()
            .str.to_uppercase()
            .alias("stock_code"),
            pl.col("description")
            .str.strip_chars()
            .str.replace_all(r"\s+", " ")
            .str.to_titlecase()
            .alias("description"),
            pl.col("country")
            .str.strip_chars()
            .str.replace_all(r"\s+", " ")
            .str.to_titlecase()
            .alias("country"),
            pl.col("customer_id")
            .cast(pl.Utf8)
            .str.strip_chars()
            .cast(pl.Float64, strict=False)
            .cast(pl.Int64, strict=False)
            .alias("customer_id"),
            pl.coalesce(
                [
                    pl.col("invoice_date")
                    .cast(pl.Utf8)
                    .str.strip_chars()
                    .str.strptime(
                        pl.Datetime("us"), format="%Y-%m-%d %H:%M:%S", strict=False
                    ),
                    pl.col("invoice_date")
                    .cast(pl.Utf8)
                    .str.strip_chars()
                    .str.strptime(
                        pl.Datetime("us"), format="%m/%d/%Y %H:%M", strict=False
                    ),
                    pl.col("invoice_date")
                    .cast(pl.Utf8)
                    .str.strip_chars()
                    .str.strptime(
                        pl.Datetime("us"), format="%m/%d/%Y %H:%M:%S", strict=False
                    ),
                    pl.col("invoice_date")
                    .cast(pl.Utf8)
                    .str.strip_chars()
                    .str.strptime(
                        pl.Datetime("us"), format="%d/%m/%Y %H:%M", strict=False
                    ),
                    pl.col("invoice_date")
                    .cast(pl.Utf8)
                    .str.strip_chars()
                    .str.strptime(
                        pl.Datetime("us"), format="%d-%m-%Y %H:%M", strict=False
                    ),
                ]
            ).alias("invoice_date"),
        )
        .filter(
            pl.col("invoice_no").is_not_null()
            & ~pl.col("invoice_no").str.starts_with("C")
            & pl.col("customer_id").is_not_null()
            & pl.col("description").is_not_null()
            & (pl.col("description").str.len_chars() > 0)
            & pl.col("invoice_date").is_not_null()
            & pl.col("quantity").is_not_null()
            & (pl.col("quantity") > 0)
            & pl.col("unit_price").is_not_null()
            & (pl.col("unit_price") > 0.0)
        )
        .with_columns(
            (pl.col("quantity").cast(pl.Float64) * pl.col("unit_price"))
            .round(2)
            .alias("line_total"),
            pl.lit(source).alias("dataset_source"),
        )
        .select(
            [
                "invoice_no",
                "stock_code",
                "description",
                "quantity",
                "invoice_date",
                "unit_price",
                "customer_id",
                "country",
                "line_total",
                "dataset_source",
            ]
        )
    )


def _scan_source_lazyframe(
    raw_csv_path: Path,
    source: DatasetSource,
) -> pl.LazyFrame:
    """Scan either the synthetic or UCI CSV with an explicit unified schema.

    Time complexity: O(1) lazy plan construction.
    Space complexity: O(1).
    """
    null_tokens = ["", "NULL", "null", "None", "NA", "nan", "NaN"]

    if source == "uci":
        uci_schema: dict[str, pl.DataType] = {
            "InvoiceNo": pl.Utf8,
            "StockCode": pl.Utf8,
            "Description": pl.Utf8,
            "Quantity": pl.Int64,
            "InvoiceDate": pl.Utf8,
            "UnitPrice": pl.Float64,
            "CustomerID": pl.Utf8,
            "Country": pl.Utf8,
        }
        return pl.scan_csv(
            raw_csv_path,
            schema_overrides=uci_schema,
            null_values=null_tokens,
            infer_schema_length=10_000,
        ).rename(UCI_COLUMN_MAP)

    if source == "synthetic":
        synth_schema: dict[str, pl.DataType] = {
            "invoice_no": pl.Utf8,
            "stock_code": pl.Utf8,
            "description": pl.Utf8,
            "quantity": pl.Int64,
            "invoice_date": pl.Utf8,
            "unit_price": pl.Float64,
            "customer_id": pl.Utf8,
            "country": pl.Utf8,
        }
        return pl.scan_csv(
            raw_csv_path,
            schema_overrides=synth_schema,
            null_values=null_tokens,
        )

    raise ValueError(f"Unsupported dataset source: {source!r}")


def build_clean_lazyframe(
    raw_csv_path: Path,
    source: DatasetSource = "synthetic",
) -> pl.LazyFrame:
    """Build the Polars lazy cleaning pipeline for ``synthetic`` or ``uci`` CSVs.

    Time complexity: O(1) to construct the logical plan; O(N) upon ``.collect()``.
    Space complexity: O(1) during plan construction; O(N_clean) upon materialization.
    """
    lf = _scan_source_lazyframe(raw_csv_path, source)
    return _normalize_and_filter_lazyframe(lf, source=source)


def run_etl_pipeline(
    raw_csv_path: Path = DEFAULT_RAW_CSV_PATH,
    clean_parquet_path: Path = DEFAULT_CLEAN_PARQUET_PATH,
    target_rows: int = DEFAULT_TARGET_ROWS,
    regenerate_raw: bool = True,
    source: DatasetSource = "synthetic",
    input_path: Path | None = None,
) -> dict[str, float | int | str]:
    """Execute synthetic or UCI CSV ingestion and lazy Polars ETL to Snappy Parquet.

    Time complexity: O(N) linear scan, lazy filter/normalization, and Snappy write.
    Space complexity: O(N_clean) for materialized cleaned frame during Parquet write.
    """
    pipeline_start = time.perf_counter()

    if source == "uci":
        if input_path is None:
            raise ValueError("--input-path is required when --source uci")
        if not input_path.exists():
            raise FileNotFoundError(f"UCI input CSV not found: {input_path}")
        csv_source_path = input_path
        count_df = pl.scan_csv(csv_source_path).select(pl.len().alias("n")).collect()
        raw_rows = int(count_df.item(0, 0))
    else:
        csv_source_path = input_path if input_path is not None else raw_csv_path
        if regenerate_raw or not csv_source_path.exists():
            raw_rows = generate_synthetic_retail_csv(
                output_path=csv_source_path,
                target_rows=target_rows,
            )
        else:
            count_df = (
                pl.scan_csv(csv_source_path).select(pl.len().alias("n")).collect()
            )
            raw_rows = int(count_df.item(0, 0))

    etl_start = time.perf_counter()
    clean_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    clean_lf = build_clean_lazyframe(csv_source_path, source=source)
    clean_df = clean_lf.collect()
    clean_df.write_parquet(clean_parquet_path, compression="snappy")
    etl_elapsed = time.perf_counter() - etl_start

    clean_rows = clean_df.height
    dropped_rows = raw_rows - clean_rows
    throughput = raw_rows / etl_elapsed if etl_elapsed > 0 else 0.0
    total_elapsed = time.perf_counter() - pipeline_start

    logger.info(
        "Polars lazy ETL [%s] completed -> %s: raw_rows=%d, clean_rows=%d, "
        "dropped_rows=%d (%.2f%%) in %.3fs (%.0f raw rows/s); total=%.3fs",
        source,
        clean_parquet_path,
        raw_rows,
        clean_rows,
        dropped_rows,
        (dropped_rows / raw_rows) * 100.0 if raw_rows else 0.0,
        etl_elapsed,
        throughput,
        total_elapsed,
    )

    return {
        "dataset_source": source,
        "raw_rows": raw_rows,
        "clean_rows": clean_rows,
        "dropped_rows": dropped_rows,
        "etl_seconds": round(etl_elapsed, 4),
        "total_seconds": round(total_elapsed, 4),
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for synthetic or UCI retail ETL runs.

    Time complexity: O(1). Space complexity: O(1).
    """
    parser = argparse.ArgumentParser(
        description="Polars Lazy ETL Pipeline for Market Basket & Anomaly Engine",
    )
    parser.add_argument(
        "--source",
        choices=("synthetic", "uci"),
        default="synthetic",
        help="Input dataset mode: 'synthetic' (default) or 'uci' (UCI Online Retail CSV).",
    )
    parser.add_argument(
        "--input-path",
        type=Path,
        default=None,
        help="Path to input CSV (required for '--source uci').",
    )
    parser.add_argument(
        "--raw-csv-path",
        type=Path,
        default=DEFAULT_RAW_CSV_PATH,
        help="Destination path for generated synthetic CSV.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=DEFAULT_CLEAN_PARQUET_PATH,
        help="Destination Snappy Parquet path.",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=DEFAULT_TARGET_ROWS,
        help="Target synthetic row count (default: 500000).",
    )
    parser.add_argument(
        "--no-regenerate",
        action="store_true",
        help="Reuse existing synthetic CSV instead of regenerating it.",
    )
    return parser


if __name__ == "__main__":
    configure_logging()
    args = _build_arg_parser().parse_args()
    run_etl_pipeline(
        raw_csv_path=args.raw_csv_path,
        clean_parquet_path=args.output_path,
        target_rows=args.rows,
        regenerate_raw=not args.no_regenerate,
        source=args.source,
        input_path=args.input_path,
    )
