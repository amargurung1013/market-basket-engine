# Technical Architecture & Interview Walkthrough (`WALKTHROUGH.md`)

This guide breaks down the core systems-engineering and analytical SQL design choices behind the **High-Throughput E-Commerce Market Basket & Anomaly Mining Engine**, referencing the actual implementation in [etl/pipeline.py](file:///home/amar/market-basket-engine/etl/pipeline.py), [mining/engine.py](file:///home/amar/market-basket-engine/mining/engine.py), and [app/main.py](file:///home/amar/market-basket-engine/app/main.py).

---

## 1. Polars Lazy Execution (`pl.scan_csv`) vs. Eager Pandas

In [build_clean_lazyframe](file:///home/amar/market-basket-engine/etl/pipeline.py#L221), we construct a logical execution plan with `pl.scan_csv(...)` rather than eagerly loading the entire 43.9 MB (500,000-row) CSV into memory up front.

### How Polars Optimizes the Query Plan Before Touching Disk
When `.collect()` is called in [run_etl_pipeline](file:///home/amar/market-basket-engine/etl/pipeline.py#L273), Polars' Rust query optimizer rewrites the logical plan before executing a single row:

1. **Predicate Pushdown**
   - Polars pushes row filters (`~pl.col("invoice_no").str.starts_with("C")`, `customer_id.is_not_null()`, `quantity > 0`, `unit_price > 0.0`) as close to the CSV scan source as possible.
   - Rows failing these checks (76,871 dropped rows, or 15.37% of the raw CSV) are discarded before downstream expressions like `line_total = quantity * unit_price` or Parquet serialization ever allocate memory for them.
2. **Projection Pushdown**
   - When querying subsets of columns (such as row counting or selective transforms), Polars prunes unused columns at the scanner boundary so unnecessary CSV fields are never parsed into Arrow buffers.
3. **Zero-GIL Parallelism & Arrow Columnar Memory**
   - Unlike Pandas—which executes single-threaded under the Python GIL, stores strings as heap-allocated Python `object` pointers, and materializes intermediate copies on every chained operation (e.g., `df[df["quantity"] > 0]` followed by `.str.strip()`)—Polars executes vectorized Rust kernels across all CPU cores over contiguous Apache Arrow buffers.
   - Result on this dataset: **500,000 raw rows cleaned and Snappy-encoded into Parquet in `0.197s` (`2,544,321 raw rows/s`)**.

---

## 2. DuckDB Deduplicated Self-Join: Complexity & Scaling to 100M+ Rows

In [mine_association_rules](file:///home/amar/market-basket-engine/mining/engine.py#L31), association rules (Support, Confidence, Lift) are computed zero-copy over `data/clean_transactions.parquet`.

### Time & Space Complexity of Our Current Implementation
Let:
- $N$ = number of clean transaction rows (`423,129`)
- $B$ = number of distinct `(invoice_no, description)` pairs in the `baskets` CTE
- $M$ = number of distinct invoices
- $k_i$ = number of distinct items inside invoice $i$
- $P$ = number of unique `(antecedent, consequent)` pairs meeting `HAVING COUNT(*) >= min_pair_count`

1. **Time Complexity**:
   $$O\left(N + \sum_{i=1}^{M} k_i^2\right)$$
   - Scanning & deduplicating `(invoice_no, description)` via hash aggregation takes $O(N)$ expected time.
   - The anti-reflexive self-join (`a.invoice_no = b.invoice_no AND a.description <> b.description`) pairs every item in invoice $i$ with the other $k_i - 1$ items in the same invoice, doing $k_i(k_i - 1)$ pair probes. For typical retail baskets ($k_i \in [2, 5]$), $\sum k_i^2$ stays small and linear in $N$, taking **`0.103s`** in DuckDB.
2. **Space Complexity**:
   $$O(B + P)$$
   - `baskets` stores $B \le N$ deduplicated `(invoice_no, description)` tuples; `pair_counts` aggregates the output hash table in $O(P)$ space ($P \le V^2$ for catalog size $V$).

### How to Scale This Architecture to 100M+ Rows
At 100M+ transaction lines (and especially with wide catalogs $V > 10^5$), a naive full self-join can hit memory limits or quadratic basket explosions. Five concrete optimizations scale this cleanly:

1. **Integer Dictionary Encoding Before the Self-Join**
   - Joining variable-length UTF-8 `description` strings wastes L2/L3 cache and hash-table memory. Map each distinct SKU to a dense `UInt32` `item_id` once, run the self-join purely on `(UInt64 invoice_id, UInt32 item_id)` tuples, and join `description` strings back only on the final pruned ruleset.
2. **Apriori / Frequency Pre-Pruning Before Pair Generation**
   - By the downward-closure property of Support, if an individual item appears in fewer than `min_pair_count` baskets, no pair containing it can ever reach `min_pair_count`. Filtering `baskets` against frequent items *before* the self-join eliminates the long tail of rare SKUs and slashes join cardinality.
3. **Guard Against Super-Baskets (Wholesale Skew)**
   - A single corporate invoice with $k_i = 2{,}000$ distinct SKUs generates $2{,}000 \times 1{,}999 \approx 4\text{M}$ pairs by itself. Cap or separate anomalous wholesale baskets (`k_i > threshold`) prior to retail affinity mining.
4. **Hash-Partitioned / Out-of-Core Execution**
   - Partition `clean_transactions` into Hive-style Parquet directories (`country=.../year=.../`) or bucket by `hash(invoice_no) % K`. Because basket co-occurrence is strictly local to an `invoice_no`, every bucket is embarrassingly parallel and fits comfortably within DuckDB's bounded memory (`SET memory_limit = ...`, `SET temp_directory = ...`) with SSD spill-to-disk if needed.
5. **Switch from Self-Join to FP-Growth / Eclat for Dense Baskets**
   - If average basket size $k_i$ grows large (e.g., grocery carts with $k_i > 30$), replace the SQL self-join with compressed prefix-tree mining (FP-Growth) or vertical bitset/tidset intersections (Eclat) to avoid materializing intermediate candidate pairs.

---

## 3. Why `STDDEV_SAMP` and `NULLIF` in Anomaly SQL Window Functions

In [detect_bulk_anomalies](file:///home/amar/market-basket-engine/mining/engine.py#L136), we compute per-product Z-scores in a single vectorized window pass:

```sql
AVG(CAST(quantity AS DOUBLE)) OVER (PARTITION BY description) AS mean_qty,
STDDEV_SAMP(CAST(quantity AS DOUBLE)) OVER (PARTITION BY description) AS stddev_qty,
(CAST(quantity AS DOUBLE) - mean_qty) / NULLIF(stddev_qty, 0.0) AS z_score
```

### Why `STDDEV_SAMP` Instead of `STDDEV_POP`
1. **Unbiased Sample Estimator (Bessel's Correction)**:
   - E-commerce transaction logs represent a finite observed sample of ongoing customer demand rather than a closed population. `STDDEV_SAMP` divides squared deviations by $n - 1$ instead of $n$, avoiding systematic underestimation of dispersion on smaller product partitions.
2. **Safe Single-Observation Behavior ($n = 1$)**:
   - When a brand-new or rare SKU has only $n = 1$ transaction in the partition, `STDDEV_POP` returns `0.0`, whereas `STDDEV_SAMP` evaluates to `NULL` (since $n - 1 = 0$). A `NULL` standard deviation prevents meaningless Z-score calculations on single-point partitions.

### Why `NULLIF(..., 0.0)`
1. **Protecting Constant-Quantity Partitions**:
   - Even when $n \ge 2$, if every customer ordered the exact same quantity of a SKU (e.g., `quantity = 1` across 500 orders), `STDDEV_SAMP(quantity)` equals `0.0`.
   - Dividing `(quantity - mean_qty) / 0.0` can raise division-by-zero errors or emit `NaN` / `Inf` depending on SQL dialect/IEEE-754 flags.
2. **Clean SQL Three-Valued Logic**:
   - `NULLIF(stddev_qty, 0.0)` converts `0.0` into `NULL`. In SQL, any arithmetic with `NULL` yields `NULL`, and `WHERE z_score > 3.0` deterministically excludes `NULL` rows without errors or `NaN` pollution in the Parquet output.
   - The exact same `NULLIF` defensive pattern protects every denominator in `mine_association_rules` (`Support`, `Confidence`, and `Lift`) and `avg_basket_value` in [app/main.py](file:///home/amar/market-basket-engine/app/main.py).
