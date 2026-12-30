"""Model selection, training and persistence for Customer Segmentation.

For *both* feature sets (Income+Score and Age+Income+Score) this module:

1. scales the features with :class:`~sklearn.preprocessing.StandardScaler`;
2. fits K-Means for k = 2..10 and records inertia + silhouette;
3. estimates an elbow k geometrically and chooses the final k by the best
   silhouette score (the elbow is reported as supporting evidence);
4. fits the final model, builds segment profiles and saves every artefact.

Run end-to-end with the real dataset::

    python -m src.train
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")  # training runs headless and only saves figures
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import (  # noqa: E402
    DATA_PATH,
    FEATURE_SETS,
    K_MAX,
    K_MIN,
    N_INIT,
    OUTPUTS_DIR,
    RANDOM_STATE,
)
from src.plots import (  # noqa: E402
    plot_clusters,
    plot_distributions,
    plot_elbow_silhouette,
    plot_profile_bars,
    plot_relationships,
)
from src.preprocess import fit_scaler, format_report, load_and_clean  # noqa: E402
from src.segments import build_profiles  # noqa: E402

SELECTION_RULE = (
    "For each feature set, k is chosen by the highest silhouette score over "
    "k=2..10 (ties resolved in favour of the smaller k). A geometric elbow "
    "k (maximum distance from the inertia chord) is reported as supporting "
    "evidence. The deployed feature set is the one whose chosen model has the "
    "higher silhouette; ties prefer the simpler 2-feature model."
)


# ---------------------------------------------------------------------------
# k selection
# ---------------------------------------------------------------------------
def find_elbow(k_values: Any, inertias: Any) -> int:
    """Geometric elbow: point of maximum distance from the first-last chord.

    This is a deterministic approximation of the visual elbow and is only used
    as supporting evidence alongside the silhouette score.
    """
    ks = np.asarray(list(k_values), dtype=float)
    ys = np.asarray(list(inertias), dtype=float)
    if len(ks) < 3:
        return int(ks[0]) if len(ks) else K_MIN

    k_span = ks.max() - ks.min()
    y_span = ys.max() - ys.min()
    k_n = (ks - ks.min()) / k_span if k_span else np.zeros_like(ks)
    y_n = (ys - ys.min()) / y_span if y_span else np.zeros_like(ys)

    p1 = np.array([k_n[0], y_n[0]])
    p2 = np.array([k_n[-1], y_n[-1]])
    direction = p2 - p1
    length = float(np.hypot(direction[0], direction[1]))
    if length == 0:
        return int(ks[0])

    distances = []
    for x, y in zip(k_n, y_n):
        p = np.array([x, y])
        cross = direction[0] * (p1[1] - p[1]) - direction[1] * (p1[0] - p[0])
        distances.append(abs(cross) / length)
    return int(ks[int(np.argmax(distances))])


def evaluate_k(
    X: np.ndarray,
    k_min: int = K_MIN,
    k_max: int = K_MAX,
    random_state: int = RANDOM_STATE,
    n_init: int = N_INIT,
) -> pd.DataFrame:
    """Fit K-Means for every k and return inertia + silhouette rows."""
    rows = []
    for k in range(k_min, k_max + 1):
        model = KMeans(n_clusters=k, random_state=random_state, n_init=n_init)
        labels = model.fit_predict(X)
        sil = float(silhouette_score(X, labels))
        rows.append(
            {
                "k": k,
                "inertia": float(model.inertia_),
                "silhouette": sil,
            }
        )
    return pd.DataFrame(rows)


def choose_k(metrics: pd.DataFrame) -> tuple[int, int]:
    """Return (chosen_k by silhouette, elbow_k)."""
    best_idx = int(metrics["silhouette"].idxmax())
    chosen_k = int(metrics.loc[best_idx, "k"])
    elbow_k = find_elbow(metrics["k"].to_numpy(), metrics["inertia"].to_numpy())
    return chosen_k, elbow_k


def fit_kmeans(X: np.ndarray, k: int) -> KMeans:
    """Fit the final K-Means with the project's fixed settings."""
    model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=N_INIT)
    model.fit(X)
    return model


# ---------------------------------------------------------------------------
# Core segmentation (used by both training and the Streamlit upload flow)
# ---------------------------------------------------------------------------
def build_segmentation(
    df: pd.DataFrame,
    features: list[str],
    k: int | None = None,
    k_min: int = K_MIN,
    k_max: int = K_MAX,
    set_key: str = "custom",
) -> dict[str, Any]:
    """Scale, evaluate k, fit and profile a segmentation.

    If ``k`` is None it is chosen automatically by silhouette; otherwise the
    supplied k is used (the full k=2..10 curve is still computed for display).
    """
    X, scaler = fit_scaler(df, features)
    metrics = evaluate_k(X, k_min=k_min, k_max=k_max)
    auto_k, elbow_k = choose_k(metrics)
    selected_k = int(k) if k is not None else auto_k

    model = fit_kmeans(X, selected_k)
    labels = model.labels_

    labeled = df.copy()
    labeled["Cluster"] = labels.astype(int)

    profile = build_profiles(labeled, features=features, n_clusters=selected_k)

    chosen_silhouette = float(
        metrics.loc[metrics["k"] == selected_k, "silhouette"].iloc[0]
    ) if (metrics["k"] == selected_k).any() else float("nan")

    bundle: dict[str, Any] = {
        "feature_set": set_key,
        "feature_label": FEATURE_SETS.get(set_key, {}).get("label", set_key),
        "features": list(features),
        "k": selected_k,
        "auto_k": auto_k,
        "elbow_k": elbow_k,
        "silhouette": chosen_silhouette,
        "selection_rule": SELECTION_RULE,
        "random_state": RANDOM_STATE,
        "n_init": N_INIT,
        "model": model,
        "scaler": scaler,
        "profile": profile,
        "metrics": metrics,
    }

    return {
        "set_key": set_key,
        "features": list(features),
        "X": X,
        "scaler": scaler,
        "metrics": metrics,
        "auto_k": auto_k,
        "elbow_k": elbow_k,
        "selected_k": selected_k,
        "chosen_silhouette": chosen_silhouette,
        "model": model,
        "labels": labels,
        "labeled": labeled,
        "profile": profile,
        "bundle": bundle,
    }


# ---------------------------------------------------------------------------
# Persistence for one feature set
# ---------------------------------------------------------------------------
def run_feature_set(
    df: pd.DataFrame,
    set_key: str,
    output_dir: str | Path = OUTPUTS_DIR,
) -> dict[str, Any]:
    """Build, plot and save all artefacts for one named feature set."""
    if set_key not in FEATURE_SETS:
        raise KeyError(f"Unknown feature set '{set_key}'. Choose from {list(FEATURE_SETS)}.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = FEATURE_SETS[set_key]
    features = config["features"]
    label = config["label"]

    result = build_segmentation(df, features, set_key=set_key)
    metrics = result["metrics"]
    profile = result["profile"]
    labeled = result["labeled"]
    model = result["model"]
    scaler = result["scaler"]
    selected_k = result["selected_k"]
    elbow_k = result["elbow_k"]

    # Plots -----------------------------------------------------------------
    fig = plot_elbow_silhouette(
        metrics, elbow_k, selected_k, feature_label=label,
        save_path=output_dir / f"elbow_silhouette_{set_key}.png",
    )
    plt.close(fig)

    fig = plot_clusters(
        labeled, result["labels"], features, model, scaler,
        X_scaled=result["X"],
        save_path=output_dir / f"clusters_{set_key}.png",
    )
    plt.close(fig)

    fig = plot_profile_bars(
        profile, save_path=output_dir / f"segment_profile_bars_{set_key}.png"
    )
    plt.close(fig)

    # Tables ----------------------------------------------------------------
    labeled.to_csv(output_dir / f"segmented_customers_{set_key}.csv", index=False)
    profile.to_csv(output_dir / f"segment_profiles_{set_key}.csv")
    metrics.to_csv(output_dir / f"metrics_{set_key}.csv", index=False)

    # Models ----------------------------------------------------------------
    joblib.dump(model, output_dir / f"kmeans_{set_key}.joblib")
    joblib.dump(scaler, output_dir / f"scaler_{set_key}.joblib")
    joblib.dump(result["bundle"], output_dir / f"bundle_{set_key}.joblib")

    result["paths"] = {
        "elbow_plot": f"elbow_silhouette_{set_key}.png",
        "cluster_plot": f"clusters_{set_key}.png",
        "profile_plot": f"segment_profile_bars_{set_key}.png",
        "labeled_csv": f"segmented_customers_{set_key}.csv",
        "profile_csv": f"segment_profiles_{set_key}.csv",
        "metrics_csv": f"metrics_{set_key}.csv",
        "model": f"kmeans_{set_key}.joblib",
        "scaler": f"scaler_{set_key}.joblib",
        "bundle": f"bundle_{set_key}.joblib",
    }
    return result


def select_primary(results: dict[str, dict[str, Any]]) -> str:
    """Pick the deployed feature set by best silhouette, then simplicity."""
    def score(key: str) -> tuple[float, int]:
        best_sil = float(results[key]["metrics"]["silhouette"].max())
        # Higher tuple wins; use negative feature count so fewer features win ties.
        return (best_sil, -len(results[key]["features"]))

    return max(results.keys(), key=score)


def save_primary(
    results: dict[str, dict[str, Any]],
    primary_key: str,
    output_dir: str | Path = OUTPUTS_DIR,
) -> dict[str, Any]:
    """Save the chosen feature set under the canonical primary filenames."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    primary = results[primary_key]
    bundle = primary["bundle"]

    joblib.dump(bundle, output_dir / "model_bundle.joblib")
    joblib.dump(primary["model"], output_dir / "kmeans_model.joblib")
    joblib.dump(primary["scaler"], output_dir / "scaler.joblib")
    primary["labeled"].to_csv(output_dir / "segmented_customers.csv", index=False)
    primary["profile"].to_csv(output_dir / "segment_profiles.csv")

    selection: dict[str, Any] = {
        "primary_feature_set": primary_key,
        "primary_feature_label": FEATURE_SETS[primary_key]["label"],
        "primary_features": primary["features"],
        "primary_k": primary["selected_k"],
        "primary_elbow_k": primary["elbow_k"],
        "primary_silhouette": primary["chosen_silhouette"],
        "selection_rule": SELECTION_RULE,
        "random_state": RANDOM_STATE,
        "n_init": N_INIT,
        "k_range": [K_MIN, K_MAX],
        "feature_sets": {},
    }
    for key, res in results.items():
        chosen_k = res["selected_k"]
        sil_at_chosen = float(
            res["metrics"].loc[res["metrics"]["k"] == chosen_k, "silhouette"].iloc[0]
        )
        selection["feature_sets"][key] = {
            "label": FEATURE_SETS[key]["label"],
            "features": res["features"],
            "chosen_k": chosen_k,
            "elbow_k": res["elbow_k"],
            "silhouette_at_chosen_k": sil_at_chosen,
            "best_silhouette": float(res["metrics"]["silhouette"].max()),
            "paths": res.get("paths", {}),
        }

    with open(output_dir / "model_selection.json", "w", encoding="utf-8") as f:
        json.dump(selection, f, indent=2)

    return selection


# ---------------------------------------------------------------------------
# End-to-end entry point
# ---------------------------------------------------------------------------
def main(data_path: str | Path = DATA_PATH) -> dict[str, Any]:
    """Run the full training pipeline on the real dataset."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("CUSTOMER SEGMENTATION — K-MEANS TRAINING")
    print("=" * 72)
    print(f"Dataset : {data_path}")
    print(f"Outputs : {OUTPUTS_DIR}")
    print(f"Settings: random_state={RANDOM_STATE}, n_init={N_INIT}, k={K_MIN}..{K_MAX}")

    df, report = load_and_clean(data_path)
    print("\n" + format_report(report))

    # EDA plots --------------------------------------------------------------
    fig = plot_distributions(df, save_path=OUTPUTS_DIR / "eda_distributions.png")
    plt.close(fig)
    fig = plot_relationships(df, save_path=OUTPUTS_DIR / "eda_relationships.png")
    plt.close(fig)

    # Both feature sets ------------------------------------------------------
    results: dict[str, dict[str, Any]] = {}
    for set_key in FEATURE_SETS:
        print("\n" + "-" * 72)
        print(f"Feature set: {set_key} — {FEATURE_SETS[set_key]['label']}")
        print("-" * 72)
        result = run_feature_set(df, set_key, OUTPUTS_DIR)
        results[set_key] = result

        print("k | inertia      | silhouette")
        for _, row in result["metrics"].iterrows():
            marker = "  <-- chosen" if int(row["k"]) == result["selected_k"] else ""
            print(f"{int(row['k']):>1} | {row['inertia']:>12.2f} | {row['silhouette']:.4f}{marker}")
        print(f"Geometric elbow k = {result['elbow_k']}")
        print(f"Chosen k          = {result['selected_k']} "
              f"(silhouette {result['chosen_silhouette']:.4f})")
        print("\nSegment profiles:")
        print(result["profile"][["Segment", "Customers", "Percentage"]].to_string())

    # Primary model ----------------------------------------------------------
    primary_key = select_primary(results)
    selection = save_primary(results, primary_key, OUTPUTS_DIR)

    print("\n" + "=" * 72)
    print("PRIMARY DEPLOYED MODEL")
    print("=" * 72)
    print(f"Feature set : {primary_key} ({FEATURE_SETS[primary_key]['label']})")
    print(f"k           : {selection['primary_k']}")
    print(f"Silhouette  : {selection['primary_silhouette']:.4f}")
    print(f"Artefacts   : {OUTPUTS_DIR}")
    print("\nDone. Start the dashboard with:  streamlit run app.py")
    return {"results": results, "selection": selection, "report": report}


if __name__ == "__main__":
    main()
