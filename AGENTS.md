# AGENTS.md

High-throughput e-commerce market basket & anomaly mining engine. Local venv is `.venv` (Python 3.14; CI runs Python 3.12). Use `.venv/bin/python` / `.venv/bin/pytest` when working here.

## Commands
- Regenerate synthetic data + clean Parquet: `.venv/bin/python -m etl.pipeline --source synthetic`
  - Default regenerates 500k-row `data/raw_retail.csv`; pass `--no-regenerate` to reuse it.
- Ingest UCI Online Retail CSV: `.venv/bin/python -m etl.pipeline --source uci --input-path <OnlineRetail.csv>`
- Mine rules + anomalies: `.venv/bin/python -m mining.engine`
- Basket analytics (top items, basket sizes, co-occurrence): `.venv/bin/python -m mining.analytics`
- K-Means segmentation + PCA diagnostics: `.venv/bin/python -m ml.segmentation`
- Regenerate static PNG charts into `outputs/`: `.venv/bin/python -m plots.charts`
- Full tests: `.venv/bin/pytest -v`
- Single test: `.venv/bin/pytest tests/test_mining.py::test_name -v`
- Benchmarks: `.venv/bin/python -m benchmarks.run_benchmark` (2 warm-up + 10 timed runs)
- Serve dashboard/API: `.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000`
- CI syntax gate: `.venv/bin/python -m compileall -q app etl mining ml plots tests benchmarks`

## Entrypoints & Architecture
- `config.py` holds shared paths, `sql_literal_path()`, and `configure_logging()`. Reuse these instead of redefining path constants or SQL escaping.
- `etl/pipeline.py`: synthetic 500k-row generator (seeded 42, affinity clusters, injected cancellations/nulls/negatives/bulk anomalies) and UCI adapter; lazy Polars into `data/clean_transactions.parquet`.
  - The raw CSV `invoice_no` mixes numeric strings and `C...` cancellations, so `pl.scan_csv` must pass explicit `schema_overrides`; schema inference fails otherwise.
- `mining/engine.py`: DuckDB self-join association rules (`min_pair_count=25`, Support/Confidence/Lift) and `STDDEV_SAMP` window Z-score anomalies (`z > 3.0`) written directly to Snappy Parquet.
- `mining/analytics.py`: DuckDB queries producing `top_items.parquet`, `basket_size_distribution.parquet`, and long-format top-18 `item_cooccurrence.parquet`.
- `ml/segmentation.py`: DuckDB customer RFM/basket feature aggregation -> log1p + StandardScaler -> K-Means k=2..10 sweep (inertia + silhouette) -> PCA 2D projection, writing `customer_segments.parquet`, `cluster_profiles.parquet`, `cluster_metrics.parquet`. NumPy/scikit-learn only; never pandas.
- `plots/charts.py`: Matplotlib `Agg`-backend static PNGs saved to `outputs/` (7 charts: Support/Confidence/Lift scatter, top-18 Lift heatmap, basket-size distribution, top-items breakdown, K-Means elbow/silhouette, PCA cluster scatter, cluster profile heatmap).
- `app/main.py`: async FastAPI serving REST and `static/index.html`; also mounts `outputs/` at `/outputs`. Endpoints: `/api/metrics`, `/api/recommendations`, `/api/anomalies`, `/api/insights/support-confidence`, `/api/insights/item-heatmap`, `/api/insights/baskets`, `/api/segments`, `/api/ml/diagnostics`, `/health`. Keep blocking DuckDB calls in `asyncio.to_thread`; use Pydantic v2 response models. Tests monkeypatch module-level Parquet path constants on `app.main` (including `CLEAN_PARQUET`, `RULES_PARQUET`, `ANOMALIES_PARQUET`, and the analytics/ML paths), so preserve those module-level names and the 404 missing-artifact behavior.
- `static/index.html`: single-file Tailwind CSS + Chart.js CDN dashboard, no build tooling. Render dynamic data with `textContent`/`createElement`, not `innerHTML` (XSS-safe convention). New interactive charts consume the new API endpoints; static PNG gallery references `/outputs/<filename>.png`.
- `benchmarks/run_benchmark.py`: logs host specs and median/p95/min/max; never use `print()` in app or pipeline code.
- `Dockerfile`: builds all Parquet artifacts and static charts at image build time (`etl.pipeline` -> `mining.engine` -> `mining.analytics` -> `ml.segmentation` -> `plots.charts`), then serves uvicorn on `${PORT:-8000}`. Update it if adding pipeline stages.

## Data & Tests
- `data/*.csv` and `data/*.parquet` are gitignored generated artifacts; do not commit them. Recreate with the pipeline commands above.
- `outputs/*.png` are generated static charts served by the API/dashboard; regenerate with `python -m plots.charts` after changing data or chart code.
- Current synthetic clean dataset: 423,129 rows, 124,671 invoices, 28 products, 8,501 customers.
- `clean_transactions.parquet` columns: `invoice_no, stock_code, description, quantity, invoice_date, unit_price, customer_id, country, line_total, dataset_source`.
- `association_rules.parquet` columns: `antecedent, consequent, antecedent_count, consequent_count, pair_count, total_baskets, support, confidence, lift`.
- `anomalies.parquet` columns: transaction fields plus `mean_qty, stddev_qty, z_score`.
- Tests use `tmp_path` fixtures and need no external services. `tests/test_api.py` checks exact status codes (`200`, `404` missing Parquet or unknown product, `422` invalid query params) and empty-Parquet behavior.
- README/WALKTHROUGH benchmark numbers are historical; re-run `benchmarks.run_benchmark` before editing those claims.

## Mandatory Engineering Constraints
- **Polars only, lazy API**: Use `pl.scan_csv` / `pl.scan_parquet` + lazy transforms + `.collect()` for ETL; avoid eager `read_csv`/`read_parquet` except tiny metadata frames. **Never import, install, or use `pandas`** anywhere (including tests/scripts).
- **Storage**: Persist analytical datasets as `.parquet` with `compression="snappy"`. Avoid intermediate CSVs after initial raw ingestion.
- **DuckDB analytical SQL**: Query Parquet directly with `read_parquet(...)` and persist results via `COPY (...) TO '...' (FORMAT PARQUET, COMPRESSION 'SNAPPY')`. Guard every ratio denominator with `NULLIF(..., 0)` / `CASE`.
- **API**: `async def` FastAPI routes; offload blocking DuckDB I/O (`asyncio.to_thread`); explicit Pydantic v2 schemas (`BaseModel`, `Field`, `ConfigDict`).
- **Frontend**: one `static/index.html`; Tailwind CSS and Chart.js CDNs only; no Node/npm/Vite/React build step.
- **Quality & observability**: strict modern type hints (`from __future__ import annotations`, `Path`, return types); every module/class/function needs complexity docstrings (Big-O for Python/Polars or SQL optimization notes for DuckDB); use `logging` + `time.perf_counter()` timers, never `print()`.
