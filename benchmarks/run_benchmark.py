"""Reproducible multi-run benchmark harness for the Market Basket & Anomaly Engine.

Captures host OS, CPU, RAM, and runtime library versions, then executes 2 warm-up
iterations followed by 10 timed iterations across:
1. Polars Lazy ETL (500k-row ``data/raw_retail.csv`` -> Snappy Parquet)
2. DuckDB Zero-Copy Mining (association rules self-join + Z-score windowing)
3. FastAPI Async Endpoints via ``TestClient`` (``/api/metrics``,
   ``/api/recommendations``, ``/api/anomalies``)

Outputs median, p95, min, and max latencies via Python ``logging`` (no ``print()``).
"""

from __future__ import annotations

import logging
import math
import os
import platform
import statistics
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import duckdb
import polars as pl
from fastapi.testclient import TestClient

from app.main import app
from etl.pipeline import (
    DEFAULT_CLEAN_PARQUET_PATH,
    DEFAULT_RAW_CSV_PATH,
    build_clean_lazyframe,
    generate_synthetic_retail_csv,
)
from mining.engine import detect_bulk_anomalies, mine_association_rules

logger = logging.getLogger(__name__)

WARMUP_RUNS = 2
TIMED_RUNS = 10


@dataclass(frozen=True)
class SummaryStats:
    """Distribution summary across repeated benchmark runs.

    Space complexity: O(1).
    """

    median: float
    p95: float
    minimum: float
    maximum: float


def _summarize(samples: list[float]) -> SummaryStats:
    """Compute median, p95 (linear interpolation), min, and max from samples.

    Time complexity: O(K log K) where K = len(samples).
    Space complexity: O(K) for sorted copy.
    """
    ordered = sorted(samples)
    n = len(ordered)
    if n == 0:
        raise ValueError("Cannot summarize empty sample list")

    median = statistics.median(ordered)
    pos = 0.95 * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    frac = pos - lo
    p95 = ordered[lo] + frac * (ordered[hi] - ordered[lo])

    return SummaryStats(
        median=round(median, 3),
        p95=round(p95, 3),
        minimum=round(ordered[0], 3),
        maximum=round(ordered[-1], 3),
    )


def _read_cpu_model() -> str:
    """Read host CPU model name from ``/proc/cpuinfo`` when available on Linux.

    Time complexity: O(F) where F is ``/proc/cpuinfo`` line count.
    Space complexity: O(1).
    """
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                _, _, value = line.partition(":")
                return value.strip()
    return platform.processor() or "unknown"


def _read_total_ram_gib() -> float:
    """Read total physical RAM in GiB from ``/proc/meminfo`` or ``os.sysconf``.

    Time complexity: O(1). Space complexity: O(1).
    """
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                kb = int(parts[1])
                return round(kb / (1024 * 1024), 2)
    if hasattr(os, "sysconf"):
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return round((pages * page_size) / (1024**3), 2)
    return 0.0


def log_host_environment() -> dict[str, str | int | float]:
    """Collect and log host hardware, OS, and engine version metadata.

    Time complexity: O(1). Space complexity: O(1).
    """
    specs: dict[str, str | int | float] = {
        "os": platform.platform(),
        "arch": platform.machine(),
        "cpu_model": _read_cpu_model(),
        "cpu_cores": os.cpu_count() or 1,
        "ram_gib": _read_total_ram_gib(),
        "python_version": platform.python_version(),
        "polars_version": pl.__version__,
        "duckdb_version": duckdb.__version__,
    }
    logger.info(
        "Host Environment | os=%s | arch=%s | cpu=%s (%d logical cores) | "
        "ram=%.2f GiB | python=%s | polars=%s | duckdb=%s",
        specs["os"],
        specs["arch"],
        specs["cpu_model"],
        specs["cpu_cores"],
        specs["ram_gib"],
        specs["python_version"],
        specs["polars_version"],
        specs["duckdb_version"],
    )
    return specs


def _ensure_base_datasets() -> None:
    """Ensure the 500k-row CSV and cleaned Parquet datasets exist before benchmarking.

    Time complexity: O(N) only if datasets are absent; O(1) otherwise.
    Space complexity: O(N_clean) if generation is triggered.
    """
    if not DEFAULT_RAW_CSV_PATH.exists():
        generate_synthetic_retail_csv(DEFAULT_RAW_CSV_PATH)
    if not DEFAULT_CLEAN_PARQUET_PATH.exists():
        df = build_clean_lazyframe(DEFAULT_RAW_CSV_PATH, source="synthetic").collect()
        df.write_parquet(DEFAULT_CLEAN_PARQUET_PATH, compression="snappy")


def benchmark_polars_etl(
    raw_csv_path: Path,
    warmup: int = WARMUP_RUNS,
    runs: int = TIMED_RUNS,
) -> tuple[SummaryStats, int, int]:
    """Benchmark Polars lazy ETL (scan -> normalize -> filter -> Snappy Parquet).

    Time complexity: O((warmup + runs) * N).
    Space complexity: O(N_clean) per iteration in an isolated temp directory.
    """
    timings_s: list[float] = []
    raw_rows = int(pl.scan_csv(raw_csv_path).select(pl.len()).collect().item(0, 0))
    clean_rows = 0

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_pq = Path(tmpdir) / "bench_clean.parquet"
        for idx in range(warmup + runs):
            t0 = time.perf_counter()
            clean_df = build_clean_lazyframe(raw_csv_path, source="synthetic").collect()
            clean_df.write_parquet(tmp_pq, compression="snappy")
            elapsed = time.perf_counter() - t0
            clean_rows = clean_df.height
            if idx >= warmup:
                timings_s.append(elapsed)

    return _summarize(timings_s), raw_rows, clean_rows


def benchmark_duckdb_mining(
    clean_parquet_path: Path,
    warmup: int = WARMUP_RUNS,
    runs: int = TIMED_RUNS,
) -> tuple[SummaryStats, SummaryStats]:
    """Benchmark DuckDB zero-copy association rules and anomaly detection.

    Time complexity: O((warmup + runs) * (N + sum(k_i^2))).
    Space complexity: O(N) transient DuckDB buffers per iteration.
    """
    rules_times_s: list[float] = []
    anom_times_s: list[float] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_rules = Path(tmpdir) / "bench_rules.parquet"
        tmp_anom = Path(tmpdir) / "bench_anom.parquet"

        for idx in range(warmup + runs):
            t0 = time.perf_counter()
            mine_association_rules(clean_parquet_path, tmp_rules)
            t1 = time.perf_counter()
            detect_bulk_anomalies(clean_parquet_path, tmp_anom)
            t2 = time.perf_counter()

            if idx >= warmup:
                rules_times_s.append(t1 - t0)
                anom_times_s.append(t2 - t1)

    return _summarize(rules_times_s), _summarize(anom_times_s)


def benchmark_api_endpoints(
    warmup: int = WARMUP_RUNS,
    runs: int = TIMED_RUNS,
) -> dict[str, SummaryStats]:
    """Benchmark FastAPI endpoints via TestClient (2 warm-up + 10 timed runs each).

    Time complexity: O((warmup + runs) * (N + R + A)) across all endpoints.
    Space complexity: O(P) response buffers.
    """
    endpoints = {
        "GET /api/metrics": "/api/metrics",
        "GET /api/recommendations": "/api/recommendations?product=Espresso%20Machine%20Pro&limit=8",
        "GET /api/anomalies": "/api/anomalies?limit=25&min_z=3.0",
    }
    results: dict[str, SummaryStats] = {}

    with TestClient(app) as client:
        for label, url in endpoints.items():
            latencies_ms: list[float] = []
            for idx in range(warmup + runs):
                t0 = time.perf_counter()
                resp = client.get(url)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code != 200:
                    raise RuntimeError(f"Benchmark endpoint {url} returned {resp.status_code}")
                if idx >= warmup:
                    latencies_ms.append(elapsed_ms)
            results[label] = _summarize(latencies_ms)

    return results


def run_all_benchmarks() -> None:
    """Execute full benchmark suite and log formatted summary metrics.

    Time complexity: Dominated by (warmup + runs) full ETL and DuckDB passes.
    Space complexity: O(N_clean).
    """
    log_host_environment()
    _ensure_base_datasets()

    raw_bytes = DEFAULT_RAW_CSV_PATH.stat().st_size
    clean_bytes = DEFAULT_CLEAN_PARQUET_PATH.stat().st_size
    compression_ratio = raw_bytes / clean_bytes if clean_bytes else 0.0

    etl_stats, raw_rows, clean_rows = benchmark_polars_etl(DEFAULT_RAW_CSV_PATH)
    rules_stats, anom_stats = benchmark_duckdb_mining(DEFAULT_CLEAN_PARQUET_PATH)
    api_stats = benchmark_api_endpoints()

    median_etl_throughput = raw_rows / etl_stats.median if etl_stats.median > 0 else 0.0

    logger.info(
        "Dataset Compression | raw_csv=%d bytes | clean_parquet=%d bytes | ratio=%.2fx | "
        "raw_rows=%d | clean_rows=%d",
        raw_bytes,
        clean_bytes,
        compression_ratio,
        raw_rows,
        clean_rows,
    )
    logger.info(
        "Polars Lazy ETL (s) | warmup=%d runs=%d | median=%.3fs (%.0f raw rows/s) | "
        "p95=%.3fs | min=%.3fs | max=%.3fs",
        WARMUP_RUNS,
        TIMED_RUNS,
        etl_stats.median,
        median_etl_throughput,
        etl_stats.p95,
        etl_stats.minimum,
        etl_stats.maximum,
    )
    logger.info(
        "DuckDB Rules Mining (s) | warmup=%d runs=%d | median=%.3fs | p95=%.3fs | "
        "min=%.3fs | max=%.3fs",
        WARMUP_RUNS,
        TIMED_RUNS,
        rules_stats.median,
        rules_stats.p95,
        rules_stats.minimum,
        rules_stats.maximum,
    )
    logger.info(
        "DuckDB Anomaly Windowing (s) | warmup=%d runs=%d | median=%.3fs | p95=%.3fs | "
        "min=%.3fs | max=%.3fs",
        WARMUP_RUNS,
        TIMED_RUNS,
        anom_stats.median,
        anom_stats.p95,
        anom_stats.minimum,
        anom_stats.maximum,
    )
    for label, stats in api_stats.items():
        logger.info(
            "API %s (ms) | warmup=%d runs=%d | median=%.2fms | p95=%.2fms | "
            "min=%.2fms | max=%.2fms",
            label,
            WARMUP_RUNS,
            TIMED_RUNS,
            stats.median,
            stats.p95,
            stats.minimum,
            stats.maximum,
        )


def _configure_logging() -> None:
    """Configure structured benchmark logging.

    Time complexity: O(1). Space complexity: O(1).
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


if __name__ == "__main__":
    _configure_logging()
    run_all_benchmarks()
