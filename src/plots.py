"""Matplotlib charts shared by the training script and the Streamlit app.

Every function returns the :class:`matplotlib.figure.Figure` so the caller can
either save it (training) or render it with ``st.pyplot`` (dashboard).
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")  # figures are saved or serialised, never shown in a window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

# A colour cycle with enough distinct colours for k up to 10.
CLUSTER_CMAP = plt.get_cmap("tab10")


def _finish(fig: plt.Figure, save_path: str | Path | None) -> plt.Figure:
    fig.tight_layout()
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# EDA
# ---------------------------------------------------------------------------
def plot_distributions(df: pd.DataFrame, save_path: str | Path | None = None) -> plt.Figure:
    """Histograms (with mean marker) for Age, Income and Score."""
    cols = [c for c in ("Age", "Income", "Score") if c in df.columns]
    n = len(cols)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.2))
    if n == 1:
        axes = [axes]

    titles = {
        "Age": "Age distribution",
        "Income": "Annual income distribution (k$)",
        "Score": "Spending score distribution (1-100)",
    }
    for ax, col in zip(axes, cols):
        values = df[col].dropna()
        ax.hist(values, bins=20, color="#4C78A8", edgecolor="white", alpha=0.9)
        mean_val = values.mean()
        ax.axvline(mean_val, color="#E45756", linestyle="--", linewidth=2,
                   label=f"Mean = {mean_val:.1f}")
        ax.set_title(titles.get(col, col))
        ax.set_xlabel(col)
        ax.set_ylabel("Number of customers")
        ax.legend(frameon=False)
    fig.suptitle("Customer distributions", fontsize=14, fontweight="bold")
    return _finish(fig, save_path)


def plot_relationships(df: pd.DataFrame, save_path: str | Path | None = None) -> plt.Figure:
    """Scatter plots for the key numeric relationships."""
    pairs = [
        ("Income", "Score", "Income vs Spending Score"),
        ("Age", "Score", "Age vs Spending Score"),
        ("Age", "Income", "Age vs Income"),
    ]
    available = [(x, y, t) for x, y, t in pairs if x in df.columns and y in df.columns]
    n = len(available)
    fig, axes = plt.subplots(1, n, figsize=(5.4 * n, 4.4))
    if n == 1:
        axes = [axes]

    for ax, (x, y, title) in zip(axes, available):
        sc = ax.scatter(
            df[x], df[y],
            c=df["Score"] if "Score" in df.columns and y != "Score" else "#4C78A8",
            cmap="viridis" if "Score" in df.columns and y != "Score" else None,
            alpha=0.75, edgecolor="white", linewidth=0.5, s=55,
        )
        ax.set_xlabel(x)
        ax.set_ylabel(y)
        ax.set_title(title)
        if y != "Score" and "Score" in df.columns:
            cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label("Spending Score")
    fig.suptitle("Relationships between customer attributes", fontsize=14, fontweight="bold")
    return _finish(fig, save_path)


# ---------------------------------------------------------------------------
# Model selection
# ---------------------------------------------------------------------------
def plot_elbow_silhouette(
    metrics: pd.DataFrame,
    elbow_k: int,
    chosen_k: int,
    feature_label: str = "",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Two-panel plot: inertia elbow and silhouette scores for k=2..10."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))

    ks = metrics["k"].to_numpy()
    inertia = metrics["inertia"].to_numpy()
    silhouette = metrics["silhouette"].to_numpy()

    ax = axes[0]
    ax.plot(ks, inertia, marker="o", color="#4C78A8", linewidth=2)
    ax.axvline(elbow_k, color="#F58518", linestyle=":", linewidth=2,
               label=f"Geometric elbow k={elbow_k}")
    ax.axvline(chosen_k, color="#E45756", linestyle="--", linewidth=2,
               label=f"Chosen k={chosen_k}")
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Within-cluster sum of squares (inertia)")
    ax.set_title("Elbow method")
    ax.set_xticks(ks)
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)

    ax = axes[1]
    ax.plot(ks, silhouette, marker="o", color="#54A24B", linewidth=2)
    best_row = metrics.loc[metrics["silhouette"].idxmax()]
    ax.scatter([best_row["k"]], [best_row["silhouette"]], s=180,
               facecolors="none", edgecolors="#E45756", linewidths=2, zorder=5,
               label=f"Best silhouette k={int(best_row['k'])} "
                     f"({best_row['silhouette']:.3f})")
    ax.axvline(chosen_k, color="#E45756", linestyle="--", linewidth=1.5)
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Silhouette score (higher is better)")
    ax.set_title("Silhouette analysis")
    ax.set_xticks(ks)
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)

    label = f" — {feature_label}" if feature_label else ""
    fig.suptitle(f"Choosing k{label}", fontsize=14, fontweight="bold")
    return _finish(fig, save_path)


# ---------------------------------------------------------------------------
# Clusters
# ---------------------------------------------------------------------------
def plot_clusters(
    df: pd.DataFrame,
    labels: Sequence[int] | np.ndarray,
    features: list[str],
    model,
    scaler,
    X_scaled: np.ndarray | None = None,
    save_path: str | Path | None = None,
    title: str | None = None,
) -> plt.Figure:
    """Plot clusters in 2D; use PCA when the model has more than 2 features."""
    labels = np.asarray(labels)
    n_clusters = int(labels.max()) + 1 if len(labels) else int(getattr(model, "n_clusters", 1))

    if X_scaled is None:
        X_scaled = scaler.transform(df[features].to_numpy(dtype=float))

    if len(features) == 2:
        # Show in original units with centres inverse-transformed.
        points = df[features].to_numpy(dtype=float)
        centres = scaler.inverse_transform(model.cluster_centers_)
        x_label, y_label = features[0], features[1]
        centre_space = "data"
    else:
        pca = PCA(n_components=2, random_state=42)
        points = pca.fit_transform(X_scaled)
        centres = pca.transform(model.cluster_centers_)
        x_label = f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% var)"
        y_label = f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% var)"
        centre_space = "pca"

    fig, ax = plt.subplots(figsize=(9.2, 6.8))
    for cid in range(n_clusters):
        mask = labels == cid
        if mask.any():
            ax.scatter(
                points[mask, 0], points[mask, 1],
                color=CLUSTER_CMAP(cid % 10), alpha=0.75, s=55,
                edgecolor="white", linewidth=0.5, label=f"Cluster {cid}",
            )
    ax.scatter(
        centres[:, 0], centres[:, 1],
        marker="X", s=260, color="black", edgecolor="white", linewidth=1.2,
        label="Centroids", zorder=6,
    )
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    default_title = (
        "Customer segments (Income vs Spending Score)"
        if len(features) == 2
        else "Customer segments projected with PCA"
    )
    ax.set_title(title or default_title)
    ax.legend(frameon=False, ncol=2, fontsize=9, loc="best")
    ax.grid(alpha=0.2)
    return _finish(fig, save_path)


def plot_profile_bars(profile: pd.DataFrame, save_path: str | Path | None = None) -> plt.Figure:
    """Bar charts of mean Age / Income / Score for every segment."""
    metrics = [c for c in ("Age_mean", "Income_mean", "Score_mean") if c in profile.columns]
    n = len(metrics)
    fig, axes = plt.subplots(1, n, figsize=(5.0 * n, 4.4))
    if n == 1:
        axes = [axes]

    titles = {
        "Age_mean": "Mean age by segment",
        "Income_mean": "Mean income by segment (k$)",
        "Score_mean": "Mean spending score by segment",
    }
    cluster_ids = profile.index.to_list()
    colors = [CLUSTER_CMAP(int(c) % 10) for c in cluster_ids]

    for ax, col in zip(axes, metrics):
        values = profile[col].astype(float)
        ax.bar([str(c) for c in cluster_ids], values, color=colors, edgecolor="white")
        ax.set_title(titles.get(col, col))
        ax.set_xlabel("Cluster")
        ax.set_ylabel(col.replace("_mean", ""))
        ax.grid(axis="y", alpha=0.25)
        for i, v in enumerate(values):
            if not np.isnan(v):
                ax.text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle("Segment profiles from actual cluster averages",
                 fontsize=14, fontweight="bold")
    return _finish(fig, save_path)
