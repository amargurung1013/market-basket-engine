# Technical Architecture & Interview Walkthrough (`WALKTHROUGH.md`)

This guide explains the core systems-engineering and analytical SQL design choices behind the **High-Throughput E-Commerce Market Basket & Anomaly Mining Engine**, referencing the implementation in [etl/pipeline.py](etl/pipeline.py), [mining/engine.py](mining/engine.py), [app/main.py](app/main.py), and [benchmarks/run_benchmark.py](benchmarks/run_benchmark.py).

---

## 1. Polars Lazy Execution (`pl.scan_csv`) vs. Eager Pandas

In `build_clean_lazyframe` ([etl/pipeline.py](etl/pipeline.py)), the ingestion pipeline builds a lazy logical plan using `pl.scan_csv(...)` instead of eagerly loading the entire 43.92 MB (500,000-row) CSV into memory up front.

### How Polars Optimizes the ETL Query Plan
Because `build_clean_lazyframe` retains and transforms all 8 raw CSV columns (plus derived `line_total` and `dataset_source`) into `data/clean_transactions.parquet`, performance gains in ETL come from **predicate pushdown**, **lazy query plan optimization**, and **vectorized Rust execution**—not column dropping:

1. **Predicate Pushdown**
   - Polars pushes row validity filters (`~pl.col("invoice_no").str.starts_with("C")`, `customer_id.is_not_null()`, `invoice_date.is_not_null()`, `quantity > 0`, `unit_price > 0.0`) ahead of downstream derived expressions (`line_total = quantity * unit_price`) and Parquet encoding.
   - The 76,871 invalid rows (15.37% of the 500,000-row synthetic CSV) are discarded before downstream multiplication, rounding, or Snappy Parquet serialization allocate buffers for them.
2. **Lazy Query Plan Optimization**
   - Chained `.with_columns(...)`, `.filter(...)`, and `.select(...)` steps construct an immutable logical plan rather than materializing intermediate DataFrames at every step. Upon `.collect()`, Polars fuses and optimizes expression evaluation in a single pass.
3. **Vectorized Rust Execution & Arrow Columnar Memory (Zero-GIL)**
   - Eager Pandas executes single-threaded under the Python GIL, stores text columns as heap-allocated Python `object` pointers, and copies buffers across intermediate filters (`df[df["Quantity"] > 0]`).
   - Polars executes vectorized Rust kernels across CPU cores over contiguous Apache Arrow buffers.
   - **Measured at 500k-row scale** (2 warm-up + 10 timed runs on AMD Ryzen 7 260, 16 logical cores, 22.10 GiB RAM): median **`0.139s`** (**`3,597,122 raw rows/s`**), p95 `0.185s`.

> **Where Projection Pushdown Applies:** Column pruning (projection pushdown) occurs downstream in **DuckDB** ([mining/engine.py](mining/engine.py) and [app/main.py](app/main.py)). When `mine_association_rules` scans `data/clean_transactions.parquet` via `read_parquet(...)`, DuckDB decodes only `invoice_no` and `description` out of the 10 Parquet columns stored on disk.

---

## 2. DuckDB Deduplicated Self-Join: Complexity & Scaling to 100M+ Rows

In `mine_association_rules` ([mining/engine.py](mining/engine.py)), Support, Confidence, and Lift are computed directly over `data/clean_transactions.parquet` via zero-copy SQL.

### Time & Space Complexity of Our Current Implementation
Let:
- $N$ = clean transaction rows (`423,129`)
- $B$ = distinct `(invoice_no, description)` pairs in the `baskets` CTE
- $M$ = distinct invoices
- $k_i$ = distinct items in invoice $i$
- $P$ = unique `(antecedent, consequent)` pairs meeting `HAVING COUNT(*) >= min_pair_count`

1. **Time Complexity**:
   $$O\left(N + \sum_{i=1}^{M} k_i^2\right)$$
   - Scanning & deduplicating `(invoice_no, description)` via hash aggregation takes $O(N)$ expected time.
   - The anti-reflexive self-join (`a.invoice_no = b.invoice_no AND a.description <> b.description`) pairs every item in invoice $i$ with the other $k_i - 1$ items in that invoice ($k_i(k_i - 1)$ probes). For typical retail baskets ($k_i \in [2, 5]$), $\sum k_i^2$ remains linear in $N$, finishing in a median of **`0.087s`** (`p95 = 0.090s`).
2. **Space Complexity**:
   $$O(B + P)$$
   - `baskets` holds $B \le N$ deduplicated `(invoice_no, description)` pairs; `pair_counts` aggregates the output hash table in $O(P)$ space ($P \le V^2$ for catalog size $V$).

### How to Scale This Architecture to 100M+ Rows
At 100M+ rows (or catalogs with $V > 10^5$ SKUs), a single unpruned self-join can hit memory pressure or quadratic basket blowup. Five architectural upgrades scale this cleanly:

1. **Integer Dictionary Encoding Before the Self-Join**
   - Joining variable-length UTF-8 `description` strings wastes CPU cache and hash-table memory. Dictionary-encode products to dense `UInt32` IDs once, run the self-join purely on `(UInt64 invoice_id, UInt32 item_id)`, and join product descriptions back only on the final pruned ruleset.
2. **Apriori / Frequency Pre-Pruning Before Pair Generation**
   - By downward closure, any item appearing in fewer than `min_pair_count` baskets cannot belong to a frequent pair. Pre-filtering `baskets` against frequent singletons *before* the self-join eliminates the long tail of rare SKUs.
3. **Capping Pathological Super-Baskets**
   - A single B2B wholesale invoice containing $k_i = 2{,}000$ distinct items generates $2{,}000 \times 1{,}999 \approx 4\text{M}$ pairs. Route oversized wholesale invoices (`k_i > threshold`) out of retail affinity mining.
4. **Hash-Partitioned / Out-of-Core Execution**
   - Because basket co-occurrence is strictly local to `invoice_no`, transactions can be hash-partitioned into $K$ shards (`hash(invoice_no) % K`) or processed out-of-core using DuckDB's bounded memory (`SET memory_limit = ...`, `SET temp_directory = ...`) with NVMe spill-to-disk.
5. **FP-Growth / Eclat for Dense Baskets**
   - When average basket cardinality $k_i$ grows large (e.g., grocery carts with $k_i > 30$), switch from SQL self-joins to compressed prefix-tree mining (FP-Growth) or vertical tidset intersections (Eclat) to avoid materializing candidate pairs.

---

## 3. Why `STDDEV_SAMP` and `NULLIF` in Anomaly SQL Window Functions

In `detect_bulk_anomalies` ([mining/engine.py](mining/engine.py)), per-product Z-scores are computed in a single vectorized window pass:

```sql
AVG(CAST(quantity AS DOUBLE)) OVER (PARTITION BY description) AS mean_qty,
STDDEV_SAMP(CAST(quantity AS DOUBLE)) OVER (PARTITION BY description) AS stddev_qty,
(CAST(quantity AS DOUBLE) - mean_qty) / NULLIF(stddev_qty, 0.0) AS z_score
```

### Why `STDDEV_SAMP` Instead of `STDDEV_POP`
1. **Unbiased Sample Estimator (Bessel's Correction)**:
   - Transaction logs represent a finite observed sample of ongoing demand rather than a closed population. `STDDEV_SAMP` divides squared deviations by $n - 1$ rather than $n$, avoiding downward bias in variance estimates for lower-volume SKUs.
2. **Safe Singleton Partitions ($n = 1$)**:
   - When a newly launched SKU has only a single order ($n = 1$), `STDDEV_POP` returns `0.0`, whereas `STDDEV_SAMP` evaluates to `NULL` (because $n - 1 = 0$), cleanly preventing bogus Z-scores on single-observation partitions.

### Why `NULLIF(..., 0.0)`
1. **Zero-Variance Partitions**:
   - Even with $n \ge 2$, if every customer purchased the exact same quantity (e.g., `quantity = 5` across every order), `STDDEV_SAMP` returns `0.0`. Dividing by `0.0` risks runtime division-by-zero errors or `NaN`/`Inf` propagation.
2. **Deterministic SQL Three-Valued Logic**:
   - `NULLIF(stddev_qty, 0.0)` turns `0.0` into `NULL`, making `z_score` evaluate to `NULL`, which `WHERE z_score > 3.0` safely excludes.
   - The same `NULLIF` defensive guard protects Support, Confidence, and Lift denominators in `mine_association_rules` and `avg_basket_value` in [app/main.py](app/main.py).
