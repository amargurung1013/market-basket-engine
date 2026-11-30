# Project Rules & Engineering Standards (`AGENTS.md`)

This document defines mandatory engineering constraints for the **High-Throughput E-Commerce Market Basket & Anomaly Mining Engine**. All contributors and coding agents must strictly adhere to every rule below.

## 1. Data Wrangling & ETL
- **Polars Only (Lazy API)**: Use `polars` exclusively for dataframe ingestion, transformation, and ETL.
- **Lazy Execution Required**: Always use lazy scan and execution primitives (`pl.scan_csv`, `pl.scan_parquet`, `.filter()`, `.with_columns()`, `.collect()`). Do not use eager `pl.read_csv` / `pl.read_parquet` for ETL pipelines unless explicitly justified on tiny metadata frames.
- **`pandas` Strictly Forbidden**: Never import, install, or use `pandas` anywhere in the codebase (including tests, scripts, or helper utilities).

## 2. Storage Format
- **Apache Parquet + Snappy**: Persist all intermediate and analytical datasets as `.parquet` files using `compression="snappy"`.
- Avoid intermediate CSVs after initial raw ingestion (`data/raw_retail.csv` -> `data/clean_transactions.parquet`).

## 3. Data Mining & Analytical SQL
- **DuckDB Zero-Copy Execution**: Use `duckdb` to execute analytical SQL queries directly against `.parquet` files (`FROM read_parquet(...)` or direct file path references) without materializing intermediate Python/pandas objects.
- Write query results directly to Parquet (`COPY (...) TO '...' (FORMAT PARQUET, COMPRESSION 'SNAPPY')`) wherever appropriate.
- Include explicit zero-division guards (`NULLIF(..., 0)` or `CASE` expressions) in all ratio metrics (e.g., Support, Confidence, Lift, Z-score).

## 4. Backend API
- **FastAPI Async**: Build the serving layer with `fastapi`, using `async def` endpoints. Ensure blocking DuckDB I/O does not stall the event loop (e.g., via `asyncio.to_thread` / FastAPI threadpool patterns where needed while preserving `async` route handlers).
- **Pydantic v2**: Define explicit `pydantic` v2 (`BaseModel`, `Field`, `ConfigDict`) response schemas for all API endpoints.

## 5. Frontend Showcase
- **Single-File Static Dashboard**: Build the UI in a single `static/index.html` file.
- **CDN Dependencies Only**: Use Tailwind CSS CDN and Chart.js CDN.
- **No Build Tooling**: Strictly no Node.js, npm, Vite, Webpack, or React build steps.

## 6. Code Quality, Typing & Observability
- **Strict Python Type Hints**: Annotate all function signatures, variables where helpful, and return types using modern Python typing (`from __future__ import annotations`, `pathlib.Path`, `pydantic.BaseModel`, etc.).
- **Algorithmic & SQL Docstrings**: Every module, class, and function must include clear docstrings documenting **time/space complexity** (Big-O) for Python/Polars operations or **SQL optimization details** (e.g., predicate pushdown, partition pruning, windowing, join cardinality, zero-copy Parquet scans) for DuckDB queries.
- **Structured Logging & Precision Timing**: Use Python's standard `logging` module with `time.perf_counter()` timers to record stage durations and throughput metrics. Never use `print()` in application or pipeline code.
