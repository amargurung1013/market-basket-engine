"""Matplotlib chart generation for market basket and ML diagnostics.

All static PNG charts are rendered with the non-interactive ``Agg`` backend and
saved under ``outputs/`` for reports, README embeds, and the web dashboard
gallery. Interactive equivalents are also rendered in ``static/index.html`` via
Chart.js from the FastAPI endpoints.

Inputs are read from Snappy Parquet using Polars lazy scans (no pandas).
"""

from __future__ import annotations

import logging
import textwrap
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.ticker import FuncFormatter

from config import (
    BASKET_DISTRIBUTION_PARQUET,
    CLUSTER_METRICS_PARQUET,
    CLUSTER_PROFILES_PARQUET,
    COOCCURRENCE_PARQUET,
    CUSTOMER_SEGMENTS_PARQUET,
    DATA_DIR,
    DEFAULT_RULES_PARQUET,
    OUTPUTS_DIR,
    TOP_ITEMS_PARQUET,
    configure_logging,
)

logger = logging.getLogger(__name__)

BG_COLOR = "#0f172a"
PANEL_COLOR = "#111c33"
TEXT_COLOR = "#e2e8f0"
MUTED_COLOR = "#94a3b8"
GRID_COLOR = "#334155"


def _apply_dark_style(ax: plt.Axes) -> None:
    """Apply the shared dark dashboard theme to a Matplotlib axes.

    Time complexity: O(1). Space complexity: O(1).
    """
    ax.set_facecolor(PANEL_COLOR)
    ax.tick_params(colors=MUTED_COLOR, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)
    ax.grid(True, color=GRID_COLOR, alpha=0.35, linestyle="--", linewidth=0.6)


def _new_figure(
    nrows: int = 1,
    ncols: int = 1,
    figsize: tuple[float, float] = (12.0, 7.0),
) -> tuple[plt.Figure, plt.Axes | np.ndarray]:
    """Create a dark-themed figure/axes pair.

    Time complexity: O(1). Space complexity: O(1).
    """
    fig, ax = plt.subplots(
        nrows=nrows, ncols=ncols, figsize=figsize, facecolor=BG_COLOR
    )
    return fig, ax


def _save_figure(fig: plt.Figure, output_path: Path) -> Path:
    """Save and close a figure with tight layout padding.

    Time complexity: O(W * H) rasterization. Space complexity: O(1) buffer.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor()
    )
    plt.close(fig)
    return output_path


def _short_label(text: str, width: int = 20) -> str:
    """Wrap a product label to a compact multi-line tick label.

    Time complexity: O(L) where L = len(text). Space complexity: O(L).
    """
    return "\n".join(textwrap.wrap(text, width=width))


def plot_support_confidence_lift(
    rules_parquet_path: Path = DEFAULT_RULES_PARQUET,
    output_path: Path = OUTPUTS_DIR / "support_confidence_lift.png",
) -> Path:
    """Plot Support vs Confidence scatter with bubble size/color encoded by Lift.

    Time complexity: O(R) for R association rules + O(W*H) rendering.
    Space complexity: O(R) arrays for plot coordinates.
    """
    if not rules_parquet_path.exists():
        raise FileNotFoundError(f"Rules Parquet not found: {rules_parquet_path}")
    rules = pl.scan_parquet(rules_parquet_path).collect()

    fig, ax = _new_figure(figsize=(12.5, 7.5))
    _apply_dark_style(ax)

    if rules.height == 0:
        ax.text(
            0.5,
            0.5,
            "No association rules available",
            ha="center",
            va="center",
            color=TEXT_COLOR,
            transform=ax.transAxes,
        )
    else:
        support = rules["support"].to_numpy().astype(float) * 100.0
        confidence = rules["confidence"].to_numpy().astype(float) * 100.0
        lift = rules["lift"].to_numpy().astype(float)
        lift_min = float(lift.min())
        lift_span = float(lift.max() - lift.min()) or 1.0
        sizes = 35.0 + ((lift - lift_min) / lift_span) * 260.0

        scatter = ax.scatter(
            support,
            confidence,
            s=sizes,
            c=lift,
            cmap="plasma",
            alpha=0.82,
            edgecolors="#f8fafc",
            linewidths=0.5,
        )
        colorbar = fig.colorbar(scatter, ax=ax, pad=0.02)
        colorbar.set_label("Lift (x)", color=TEXT_COLOR)
        colorbar.ax.tick_params(colors=MUTED_COLOR)
        colorbar.outline.set_edgecolor(GRID_COLOR)

        top_row = rules.sort("lift", descending=True).head(1).to_dicts()[0]
        ax.annotate(
            (
                f"Top rule by Lift\n{top_row['antecedent']} -> {top_row['consequent']}\n"
                f"Lift {float(top_row['lift']):.2f}x | Confidence "
                f"{float(top_row['confidence']) * 100.0:.1f}% | Support "
                f"{float(top_row['support']) * 100.0:.2f}%"
            ),
            xy=(
                float(top_row["support"]) * 100.0,
                float(top_row["confidence"]) * 100.0,
            ),
            xytext=(1.4, 28.0),
            textcoords="data",
            fontsize=8.5,
            color=TEXT_COLOR,
            ha="left",
            va="center",
            arrowprops={
                "arrowstyle": "->",
                "color": "#fbbf24",
                "lw": 1.2,
                "shrinkA": 4,
                "shrinkB": 10,
            },
            bbox={
                "boxstyle": "round,pad=0.35",
                "fc": "#1e293b",
                "ec": GRID_COLOR,
                "alpha": 0.9,
            },
        )

        ax.set_xlabel("Support (%) of all baskets", color=TEXT_COLOR, fontsize=11)
        ax.set_ylabel(
            "Confidence (%) P(consequent | antecedent)", color=TEXT_COLOR, fontsize=11
        )

    ax.set_title(
        "Association Rules: Support vs Confidence (bubble size & color = Lift)",
        color=TEXT_COLOR,
        fontsize=14,
        fontweight="bold",
        pad=14,
    )
    return _save_figure(fig, output_path)


def plot_item_lift_heatmap(
    cooccurrence_parquet_path: Path = COOCCURRENCE_PARQUET,
    output_path: Path = OUTPUTS_DIR / "item_lift_heatmap.png",
) -> Path:
    """Plot the top-N item-by-item Lift heatmap with annotated cell values.

    Time complexity: O(N^2) for N top products + O(W*H) rendering.
    Space complexity: O(N^2) matrix buffer.
    """
    if not cooccurrence_parquet_path.exists():
        raise FileNotFoundError(
            f"Co-occurrence Parquet not found: {cooccurrence_parquet_path}"
        )
    cooc = pl.scan_parquet(cooccurrence_parquet_path).collect()

    fig, ax = _new_figure(figsize=(14.5, 12.5))
    _apply_dark_style(ax)

    if cooc.height == 0:
        ax.text(
            0.5,
            0.5,
            "No co-occurrence matrix available",
            ha="center",
            va="center",
            color=TEXT_COLOR,
            transform=ax.transAxes,
        )
        ax.set_title(
            "Top Item Lift Heatmap", color=TEXT_COLOR, fontsize=14, fontweight="bold"
        )
        return _save_figure(fig, output_path)

    order_df = (
        cooc.group_by("antecedent")
        .agg(pl.col("antecedent_rank").min().alias("rank"))
        .sort("rank")
    )
    products = order_df["antecedent"].to_list()
    index = {product: idx for idx, product in enumerate(products)}
    n_items = len(products)
    matrix = np.full((n_items, n_items), np.nan, dtype=float)

    for row in cooc.iter_rows(named=True):
        i = index.get(str(row["antecedent"]))
        j = index.get(str(row["consequent"]))
        if i is not None and j is not None:
            matrix[i, j] = float(row["lift"])

    masked = np.ma.masked_invalid(matrix)
    cmap = plt.get_cmap("magma").with_extremes(bad=BG_COLOR)
    image = ax.imshow(
        masked,
        cmap=cmap,
        aspect="auto",
        vmin=1.0,
        vmax=max(2.0, float(np.nanmax(matrix)) if np.isfinite(matrix).any() else 2.0),
    )
    colorbar = fig.colorbar(image, ax=ax, pad=0.02)
    colorbar.set_label("Lift (x)", color=TEXT_COLOR)
    colorbar.ax.tick_params(colors=MUTED_COLOR)
    colorbar.outline.set_edgecolor(GRID_COLOR)

    labels = [_short_label(product, width=18) for product in products]
    ax.set_xticks(
        range(n_items),
        labels=labels,
        rotation=55,
        ha="right",
        color=MUTED_COLOR,
        fontsize=8,
    )
    ax.set_yticks(range(n_items), labels=labels, color=MUTED_COLOR, fontsize=8)
    ax.set_xlabel(
        "Consequent (Top 18 products by basket frequency)",
        color=TEXT_COLOR,
        fontsize=11,
    )
    ax.set_ylabel("Antecedent", color=TEXT_COLOR, fontsize=11)

    max_value = float(np.nanmax(matrix)) if np.isfinite(matrix).any() else 1.0
    threshold = (1.0 + max_value) / 2.0
    for i in range(n_items):
        for j in range(n_items):
            value = matrix[i, j]
            if not np.isfinite(value):
                continue
            text_color = "#0f172a" if value >= threshold and i != j else TEXT_COLOR
            ax.text(
                j,
                i,
                f"{value:.1f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=6.5,
            )

    ax.grid(False)
    ax.set_title(
        "Top 18 Product Co-Occurrence Lift Heatmap",
        color=TEXT_COLOR,
        fontsize=15,
        fontweight="bold",
        pad=14,
    )
    return _save_figure(fig, output_path)


def plot_basket_size_distribution(
    basket_distribution_parquet_path: Path = BASKET_DISTRIBUTION_PARQUET,
    output_path: Path = OUTPUTS_DIR / "basket_size_distribution.png",
) -> Path:
    """Plot basket-size histogram with invoice share and avg basket value line.

    Time complexity: O(B) buckets + O(W*H) rendering.
    Space complexity: O(B) plot arrays.
    """
    if not basket_distribution_parquet_path.exists():
        raise FileNotFoundError(
            f"Basket distribution Parquet not found: {basket_distribution_parquet_path}"
        )
    dist = (
        pl.scan_parquet(basket_distribution_parquet_path).collect().sort("basket_size")
    )

    fig, ax = _new_figure(figsize=(11.5, 6.5))
    _apply_dark_style(ax)

    if dist.height == 0:
        ax.text(
            0.5,
            0.5,
            "No basket distribution available",
            ha="center",
            va="center",
            color=TEXT_COLOR,
            transform=ax.transAxes,
        )
    else:
        sizes = dist["basket_size"].to_numpy()
        counts = dist["invoice_count"].to_numpy()
        shares = dist["invoice_share"].to_numpy() * 100.0
        avg_values = dist["avg_basket_value"].to_numpy()

        bars = ax.bar(
            sizes,
            counts,
            color="#6366f1",
            edgecolor="#a5b4fc",
            linewidth=0.8,
            alpha=0.9,
            label="Invoices",
        )
        for bar, share in zip(bars, shares, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{share:.1f}%",
                ha="center",
                va="bottom",
                color=TEXT_COLOR,
                fontsize=8.5,
            )

        ax.set_xticks(sizes)
        ax.set_xlabel("Distinct items per basket", color=TEXT_COLOR, fontsize=11)
        ax.set_ylabel("Invoice count", color=TEXT_COLOR, fontsize=11)
        ax.set_ylim(0, float(counts.max()) * 1.18)

        twin = ax.twinx()
        twin.set_facecolor("none")
        twin.plot(
            sizes,
            avg_values,
            color="#34d399",
            marker="o",
            linewidth=2.2,
            label="Avg basket value ($)",
        )
        twin.set_ylabel("Average basket value ($)", color="#34d399", fontsize=11)
        twin.tick_params(axis="y", colors="#34d399", labelsize=9)
        for spine in twin.spines.values():
            spine.set_color(GRID_COLOR)
        twin.grid(False)

        handles_left, labels_left = ax.get_legend_handles_labels()
        handles_right, labels_right = twin.get_legend_handles_labels()
        legend = ax.legend(
            handles_left + handles_right,
            labels_left + labels_right,
            loc="upper left",
            facecolor=PANEL_COLOR,
            edgecolor=GRID_COLOR,
        )
        for text in legend.get_texts():
            text.set_color(TEXT_COLOR)

    ax.set_title(
        "Basket Size Distribution & Average Basket Value",
        color=TEXT_COLOR,
        fontsize=14,
        fontweight="bold",
        pad=14,
    )
    return _save_figure(fig, output_path)


def plot_top_items_breakdown(
    top_items_parquet_path: Path = TOP_ITEMS_PARQUET,
    output_path: Path = OUTPUTS_DIR / "top_items_breakdown.png",
) -> Path:
    """Plot top-selling products by revenue and by units in two panels.

    Time complexity: O(P log P) sorting up to 20 products + rendering.
    Space complexity: O(P) plot arrays.
    """
    if not top_items_parquet_path.exists():
        raise FileNotFoundError(
            f"Top items Parquet not found: {top_items_parquet_path}"
        )
    items = pl.scan_parquet(top_items_parquet_path).collect()

    fig, axes = _new_figure(nrows=1, ncols=2, figsize=(15.5, 8.0))
    ax_rev, ax_units = axes[0], axes[1]

    if items.height == 0:
        ax_rev.text(
            0.5,
            0.5,
            "No top-item data",
            ha="center",
            va="center",
            color=TEXT_COLOR,
            transform=ax_rev.transAxes,
        )
    else:
        rev_top = items.sort("total_revenue", descending=True).head(15)
        rev_names = [
            _short_label(str(v), width=24) for v in rev_top["description"].to_list()
        ]
        rev_values = rev_top["total_revenue"].to_numpy()
        ax_rev.barh(
            range(len(rev_names)),
            rev_values[::-1],
            color="#10b981",
            edgecolor="#6ee7b7",
            alpha=0.9,
        )
        ax_rev.set_yticks(
            range(len(rev_names)), labels=rev_names[::-1], color=MUTED_COLOR, fontsize=8
        )
        ax_rev.set_xlabel("Revenue ($)", color=TEXT_COLOR, fontsize=10)
        ax_rev.set_title(
            "Top 15 by Revenue", color=TEXT_COLOR, fontsize=12, fontweight="bold"
        )
        _apply_dark_style(ax_rev)
        ax_rev.set_xlim(0, float(rev_values.max()) * 1.22)
        ax_rev.xaxis.set_major_formatter(
            FuncFormatter(lambda value, _pos: f"${value / 1_000_000:.0f}M")
        )
        for idx, value in enumerate(rev_values[::-1]):
            ax_rev.text(
                value,
                idx,
                f" ${value / 1_000_000:.2f}M",
                va="center",
                color=TEXT_COLOR,
                fontsize=7.5,
            )

        unit_top = items.sort("total_units", descending=True).head(15)
        unit_names = [
            _short_label(str(v), width=24) for v in unit_top["description"].to_list()
        ]
        unit_values = unit_top["total_units"].to_numpy()
        ax_units.barh(
            range(len(unit_names)),
            unit_values[::-1],
            color="#6366f1",
            edgecolor="#a5b4fc",
            alpha=0.9,
        )
        ax_units.set_yticks(
            range(len(unit_names)),
            labels=unit_names[::-1],
            color=MUTED_COLOR,
            fontsize=8,
        )
        ax_units.set_xlabel("Units sold", color=TEXT_COLOR, fontsize=10)
        ax_units.set_title(
            "Top 15 by Units Sold", color=TEXT_COLOR, fontsize=12, fontweight="bold"
        )
        _apply_dark_style(ax_units)
        ax_units.xaxis.set_major_formatter(
            FuncFormatter(lambda value, _pos: f"{int(value):,}")
        )

    fig.suptitle(
        "Top-Selling Product Breakdown",
        color=TEXT_COLOR,
        fontsize=15,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _save_figure(fig, output_path)


def plot_kmeans_elbow_silhouette(
    cluster_metrics_parquet_path: Path = CLUSTER_METRICS_PARQUET,
    output_path: Path = OUTPUTS_DIR / "kmeans_elbow_silhouette.png",
) -> Path:
    """Plot K-Means elbow inertia and silhouette score across candidate k values.

    Time complexity: O(K) points + rendering. Space complexity: O(K).
    """
    if not cluster_metrics_parquet_path.exists():
        raise FileNotFoundError(
            f"Cluster metrics Parquet not found: {cluster_metrics_parquet_path}"
        )
    metrics = pl.scan_parquet(cluster_metrics_parquet_path).collect().sort("k")

    fig, ax = _new_figure(figsize=(11.0, 6.2))
    _apply_dark_style(ax)

    if metrics.height == 0:
        ax.text(
            0.5,
            0.5,
            "No cluster metrics available",
            ha="center",
            va="center",
            color=TEXT_COLOR,
            transform=ax.transAxes,
        )
    else:
        ks = metrics["k"].to_numpy()
        inertia = metrics["inertia"].to_numpy()
        silhouette = metrics["silhouette"].to_numpy()

        ax.plot(
            ks,
            inertia,
            color="#818cf8",
            marker="o",
            linewidth=2.2,
            label="Inertia (elbow)",
        )
        ax.set_xlabel("Number of clusters (k)", color=TEXT_COLOR, fontsize=11)
        ax.set_ylabel("Inertia / WCSS", color="#818cf8", fontsize=11)
        ax.tick_params(axis="y", colors="#818cf8")
        ax.set_xticks(ks)

        twin = ax.twinx()
        twin.set_facecolor("none")
        twin.plot(
            ks,
            silhouette,
            color="#fbbf24",
            marker="s",
            linewidth=2.2,
            label="Silhouette score",
        )
        twin.set_ylabel("Silhouette score", color="#fbbf24", fontsize=11)
        twin.tick_params(axis="y", colors="#fbbf24")
        for spine in twin.spines.values():
            spine.set_color(GRID_COLOR)
        twin.grid(False)

        best_rows = metrics.filter(pl.col("is_best"))
        if best_rows.height > 0:
            best_k = int(best_rows["k"][0])
            best_sil = float(best_rows["silhouette"][0])
            ax.axvline(
                best_k, color="#34d399", linestyle="--", linewidth=1.5, alpha=0.8
            )
            ax.annotate(
                f"Selected k={best_k}\nsilhouette={best_sil:.3f}",
                xy=(best_k, float(metrics.filter(pl.col("k") == best_k)["inertia"][0])),
                xytext=(12, 18),
                textcoords="offset points",
                color="#34d399",
                fontsize=9,
                bbox={
                    "boxstyle": "round,pad=0.3",
                    "fc": "#1e293b",
                    "ec": "#34d399",
                    "alpha": 0.9,
                },
            )

    ax.set_title(
        "K-Means Diagnostics: Elbow Curve & Silhouette Score",
        color=TEXT_COLOR,
        fontsize=14,
        fontweight="bold",
        pad=14,
    )
    return _save_figure(fig, output_path)


def plot_cluster_pca_scatter(
    segments_parquet_path: Path = CUSTOMER_SEGMENTS_PARQUET,
    output_path: Path = OUTPUTS_DIR / "customer_cluster_pca.png",
) -> Path:
    """Plot 2D PCA customer clusters with labeled centroids.

    Time complexity: O(C) scatter points + rendering. Space complexity: O(C).
    """
    if not segments_parquet_path.exists():
        raise FileNotFoundError(
            f"Customer segments Parquet not found: {segments_parquet_path}"
        )
    segments = pl.scan_parquet(segments_parquet_path).collect()

    fig, ax = _new_figure(figsize=(12.0, 7.5))
    _apply_dark_style(ax)

    if segments.height == 0:
        ax.text(
            0.5,
            0.5,
            "No customer segments available",
            ha="center",
            va="center",
            color=TEXT_COLOR,
            transform=ax.transAxes,
        )
    else:
        palette = plt.get_cmap("tab10")
        clusters = sorted(int(v) for v in segments["cluster"].unique().to_list())
        for cluster_id in clusters:
            subset = segments.filter(pl.col("cluster") == cluster_id)
            color = palette(cluster_id % 10)
            ax.scatter(
                subset["pca_x"].to_numpy(),
                subset["pca_y"].to_numpy(),
                s=14,
                alpha=0.45,
                color=color,
                label=f"Cluster {cluster_id} (n={subset.height})",
                edgecolors="none",
            )
            centroid_x = float(subset["pca_x"].mean())
            centroid_y = float(subset["pca_y"].mean())
            ax.scatter(
                [centroid_x],
                [centroid_y],
                s=190,
                marker="X",
                color=color,
                edgecolors="#f8fafc",
                linewidths=1.5,
                zorder=5,
            )
            ax.annotate(
                f"C{cluster_id}",
                xy=(centroid_x, centroid_y),
                xytext=(8, 8),
                textcoords="offset points",
                color="#f8fafc",
                fontsize=10,
                fontweight="bold",
                bbox={
                    "boxstyle": "round,pad=0.25",
                    "fc": "#1e293b",
                    "ec": color,
                    "alpha": 0.9,
                },
            )

        legend = ax.legend(
            loc="best", facecolor=PANEL_COLOR, edgecolor=GRID_COLOR, fontsize=9
        )
        for text in legend.get_texts():
            text.set_color(TEXT_COLOR)
        ax.set_xlabel("Principal Component 1", color=TEXT_COLOR, fontsize=11)
        ax.set_ylabel("Principal Component 2", color=TEXT_COLOR, fontsize=11)

    ax.set_title(
        "K-Means Customer Segments (2D PCA Projection)",
        color=TEXT_COLOR,
        fontsize=14,
        fontweight="bold",
        pad=14,
    )
    return _save_figure(fig, output_path)


def plot_cluster_profile_heatmap(
    profiles_parquet_path: Path = CLUSTER_PROFILES_PARQUET,
    output_path: Path = OUTPUTS_DIR / "cluster_profile_heatmap.png",
) -> Path:
    """Plot standardized cluster feature profiles with raw mean annotations.

    Time complexity: O(K * F) matrix + rendering. Space complexity: O(K * F).
    """
    if not profiles_parquet_path.exists():
        raise FileNotFoundError(
            f"Cluster profiles Parquet not found: {profiles_parquet_path}"
        )
    profiles = pl.scan_parquet(profiles_parquet_path).collect().sort("cluster")

    feature_columns = [
        "recency_days",
        "frequency",
        "monetary",
        "avg_basket_value",
        "avg_basket_size",
        "distinct_products",
        "total_units",
        "avg_unit_price",
    ]

    fig, ax = _new_figure(figsize=(11.5, 6.8))
    _apply_dark_style(ax)

    if profiles.height == 0:
        ax.text(
            0.5,
            0.5,
            "No cluster profiles available",
            ha="center",
            va="center",
            color=TEXT_COLOR,
            transform=ax.transAxes,
        )
    else:
        clusters = profiles["cluster"].to_list()
        raw_matrix = np.column_stack(
            [
                profiles[col].to_numpy().astype(float)
                if col in profiles.columns
                else np.zeros(profiles.height)
                for col in feature_columns
            ]
        )
        means = raw_matrix.mean(axis=0)
        stds = raw_matrix.std(axis=0)
        stds = np.where(stds == 0.0, 1.0, stds)
        z_matrix = ((raw_matrix - means) / stds).T

        image = ax.imshow(z_matrix, cmap="coolwarm", aspect="auto", vmin=-2.0, vmax=2.0)
        colorbar = fig.colorbar(image, ax=ax, pad=0.02)
        colorbar.set_label("Z-score across clusters", color=TEXT_COLOR)
        colorbar.ax.tick_params(colors=MUTED_COLOR)
        colorbar.outline.set_edgecolor(GRID_COLOR)

        pretty_features = [col.replace("_", " ").title() for col in feature_columns]
        ax.set_yticks(
            range(len(feature_columns)),
            labels=pretty_features,
            color=TEXT_COLOR,
            fontsize=9,
        )
        ax.set_xticks(
            range(len(clusters)),
            labels=[f"Cluster {c}" for c in clusters],
            color=TEXT_COLOR,
            fontsize=9,
        )
        ax.grid(False)

        for feature_idx in range(len(feature_columns)):
            for cluster_idx in range(len(clusters)):
                raw_value = raw_matrix[cluster_idx, feature_idx]
                z_value = z_matrix[feature_idx, cluster_idx]
                text_color = "#0f172a" if z_value > 1.1 else TEXT_COLOR
                ax.text(
                    cluster_idx,
                    feature_idx,
                    f"{raw_value:,.1f}",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=8.5,
                )

    ax.set_title(
        "Customer Segment Profiles (color = z-score, label = raw mean)",
        color=TEXT_COLOR,
        fontsize=14,
        fontweight="bold",
        pad=14,
    )
    return _save_figure(fig, output_path)


def generate_all_charts(
    output_dir: Path = OUTPUTS_DIR,
    data_dir: Path = DATA_DIR,
) -> dict[str, str | int]:
    """Generate every static PNG chart into ``output_dir``.

    Time complexity: O(R + N^2 + C + K*F) dominated by plotting data loads.
    Space complexity: O(N^2 + C) transient plot buffers (one chart at a time).
    """
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[str, object, Path]] = [
        (
            "support_confidence_lift.png",
            plot_support_confidence_lift,
            data_dir / "association_rules.parquet",
        ),
        (
            "item_lift_heatmap.png",
            plot_item_lift_heatmap,
            data_dir / "item_cooccurrence.parquet",
        ),
        (
            "basket_size_distribution.png",
            plot_basket_size_distribution,
            data_dir / "basket_size_distribution.parquet",
        ),
        (
            "top_items_breakdown.png",
            plot_top_items_breakdown,
            data_dir / "top_items.parquet",
        ),
        (
            "kmeans_elbow_silhouette.png",
            plot_kmeans_elbow_silhouette,
            data_dir / "cluster_metrics.parquet",
        ),
        (
            "customer_cluster_pca.png",
            plot_cluster_pca_scatter,
            data_dir / "customer_segments.parquet",
        ),
        (
            "cluster_profile_heatmap.png",
            plot_cluster_profile_heatmap,
            data_dir / "cluster_profiles.parquet",
        ),
    ]

    generated: list[str] = []
    for filename, func, source_path in jobs:
        destination = output_dir / filename
        t_chart = time.perf_counter()
        func(source_path, destination)  # type: ignore[operator]
        logger.info(
            "Saved chart %s in %.3fs", destination, time.perf_counter() - t_chart
        )
        generated.append(str(destination))

    elapsed = time.perf_counter() - t0
    logger.info(
        "Generated %d charts into %s in %.3fs", len(generated), output_dir, elapsed
    )
    return {
        "charts_generated": len(generated),
        "charts_seconds": round(elapsed, 4),
        "output_dir": str(output_dir),
    }


if __name__ == "__main__":
    configure_logging()
    generate_all_charts()
