"""Unit tests for the Polars lazy ETL pipeline and UCI Online Retail adapter."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from etl.pipeline import run_etl_pipeline


def test_synthetic_etl_filters_and_normalizes(tmp_path: Path) -> None:
    """Verify synthetic ETL drops invalid rows and normalizes casing/whitespace.

    Time complexity: O(N) on fixture rows. Space complexity: O(N).
    """
    raw_csv = tmp_path / "raw.csv"
    clean_pq = tmp_path / "clean.parquet"

    raw_csv.write_text(
        "\n".join(
            [
                "invoice_no,stock_code,description,quantity,invoice_date,unit_price,customer_id,country",
                "500001, tech-101 ,  usb-c   hub  ,2,2025-02-01 10:15:00,49.99,12345,  united   kingdom ",
                "C500002,TECH-101,USB-C Hub,-2,2025-02-01 10:20:00,49.99,12345,Germany",
                " c500003 ,TECH-101,USB-C Hub,1,2025-02-01 10:25:00,49.99,12345,Germany",
                "500004,TECH-102,Mechanical Keyboard,1,2025-02-01 10:30:00,119.50,,France",
                "500005,TECH-102,Mechanical Keyboard,0,2025-02-01 10:35:00,119.50,12346,France",
                "500006,TECH-102,Mechanical Keyboard,-4,2025-02-01 10:40:00,119.50,12346,France",
                "500007,TECH-103,Ergonomic Mouse,2,2025-02-01 10:45:00,0.0,12347,Spain",
                "500008,TECH-103,   ,2,2025-02-01 10:50:00,19.99,12347,Spain",
                "500009,TECH-104,MONITOR   STAND,3,2025-02-01 11:00:00,25.00,12348,germany",
            ]
        ),
        encoding="utf-8",
    )

    stats = run_etl_pipeline(
        raw_csv_path=raw_csv,
        clean_parquet_path=clean_pq,
        regenerate_raw=False,
        source="synthetic",
    )

    assert stats["raw_rows"] == 9
    assert stats["clean_rows"] == 2
    assert stats["dropped_rows"] == 7
    assert stats["dataset_source"] == "synthetic"

    df = pl.scan_parquet(clean_pq).collect()
    assert df.height == 2
    assert df["invoice_no"].to_list() == ["500001", "500009"]
    assert df["stock_code"].to_list() == ["TECH-101", "TECH-104"]
    assert df["description"].to_list() == ["Usb-C Hub", "Monitor Stand"]
    assert df["country"].to_list() == ["United Kingdom", "Germany"]
    assert df["line_total"].to_list() == [99.98, 75.0]
    assert df["dataset_source"].to_list() == ["synthetic", "synthetic"]


def test_uci_adapter_ingests_and_normalizes(tmp_path: Path) -> None:
    """Verify UCI Online Retail CSV schema maps cleanly to unified Parquet schema.

    Time complexity: O(N) on fixture rows. Space complexity: O(N).
    """
    uci_csv = tmp_path / "uci_retail.csv"
    clean_pq = tmp_path / "uci_clean.parquet"

    uci_csv.write_text(
        "\n".join(
            [
                "InvoiceNo,StockCode,Description,Quantity,InvoiceDate,UnitPrice,CustomerID,Country",
                "536365,85123A,  WHITE   HANGING HEART  ,6,12/1/2010 8:26,2.55,17850.0,  united   kingdom ",
                "536366,71053,WHITE METAL LANTERN,2,2010-12-01 08:28:00,3.39,17850,United Kingdom",
                "C536379,D,Discount,-1,12/1/2010 9:41,27.50,14527.0,United Kingdom",
                "536380,22423,REGENCY CAKESTAND,1,12/1/2010 9:45,12.75,,United Kingdom",
                "536381,22424,ALARM CLOCK,0,12/1/2010 9:50,3.75,15311.0,France",
            ]
        ),
        encoding="utf-8",
    )

    stats = run_etl_pipeline(
        clean_parquet_path=clean_pq,
        source="uci",
        input_path=uci_csv,
    )

    assert stats["dataset_source"] == "uci"
    assert stats["raw_rows"] == 5
    assert stats["clean_rows"] == 2

    df = pl.scan_parquet(clean_pq).collect()
    assert df.columns == [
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
    assert df["customer_id"].dtype == pl.Int64
    assert df["customer_id"].to_list() == [17850, 17850]
    assert df["description"].to_list() == ["White Hanging Heart", "White Metal Lantern"]
    assert df["country"].to_list() == ["United Kingdom", "United Kingdom"]
    assert df["line_total"].to_list() == [15.3, 6.78]
    assert df["dataset_source"].to_list() == ["uci", "uci"]


def test_uci_requires_valid_input_path(tmp_path: Path) -> None:
    """Verify UCI mode validates missing or non-existent input paths.

    Time complexity: O(1). Space complexity: O(1).
    """
    clean_pq = tmp_path / "out.parquet"

    with pytest.raises(ValueError, match="--input-path is required"):
        run_etl_pipeline(clean_parquet_path=clean_pq, source="uci", input_path=None)

    with pytest.raises(FileNotFoundError):
        run_etl_pipeline(
            clean_parquet_path=clean_pq,
            source="uci",
            input_path=tmp_path / "missing.csv",
        )
