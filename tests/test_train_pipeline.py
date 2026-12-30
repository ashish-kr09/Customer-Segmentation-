"""Integration tests for k selection, artefact saving and primary selection."""

from __future__ import annotations

import json

import joblib

from src.predict import load_bundle, predict_customer
from src.train import (
    build_segmentation,
    evaluate_k,
    find_elbow,
    run_feature_set,
    save_primary,
    select_primary,
)


def test_evaluate_k_covers_2_to_10(clean_frame):
    from src.preprocess import fit_scaler

    X, _ = fit_scaler(clean_frame, ["Income", "Score"])
    metrics = evaluate_k(X)
    assert list(metrics["k"]) == list(range(2, 11))
    assert metrics["inertia"].gt(0).all()
    assert metrics["silhouette"].between(-1, 1).all()


def test_find_elbow_returns_a_valid_k():
    # Clearly decreasing-then-flat inertia curve.
    ks = list(range(2, 11))
    inertia = [1000, 400, 180, 90, 70, 60, 55, 52, 50]
    elbow = find_elbow(ks, inertia)
    assert elbow in ks
    assert 2 <= elbow <= 10


def test_build_segmentation_manual_k(clean_frame):
    result = build_segmentation(clean_frame, ["Income", "Score"], k=4)
    assert result["selected_k"] == 4
    assert result["model"].n_clusters == 4
    assert set(result["labeled"]["Cluster"].unique()).issubset(set(range(4)))
    assert len(result["profile"]) == 4


def test_run_feature_set_writes_all_artefacts(clean_frame, tmp_path):
    result = run_feature_set(clean_frame, "income_score", tmp_path)

    expected = [
        "elbow_silhouette_income_score.png",
        "clusters_income_score.png",
        "segment_profile_bars_income_score.png",
        "segmented_customers_income_score.csv",
        "segment_profiles_income_score.csv",
        "metrics_income_score.csv",
        "kmeans_income_score.joblib",
        "scaler_income_score.joblib",
        "bundle_income_score.joblib",
    ]
    for name in expected:
        assert (tmp_path / name).exists(), f"missing artefact {name}"

    # Saved labelled data carries the cluster column and all rows.
    import pandas as pd

    labeled = pd.read_csv(tmp_path / "segmented_customers_income_score.csv")
    assert "Cluster" in labeled.columns
    assert len(labeled) == len(clean_frame)

    # Saved bundle reloads and predicts.
    bundle = joblib.load(tmp_path / "bundle_income_score.joblib")
    assert predict_customer(bundle, Income=25, Score=20)["cluster"] in range(
        result["selected_k"]
    )


def test_both_feature_sets_and_primary_selection(clean_frame, tmp_path):
    results = {
        key: run_feature_set(clean_frame, key, tmp_path)
        for key in ("income_score", "age_income_score")
    }
    primary_key = select_primary(results)
    assert primary_key in results

    selection = save_primary(results, primary_key, tmp_path)

    for name in (
        "model_bundle.joblib",
        "kmeans_model.joblib",
        "scaler.joblib",
        "segmented_customers.csv",
        "segment_profiles.csv",
        "model_selection.json",
    ):
        assert (tmp_path / name).exists()

    with open(tmp_path / "model_selection.json", encoding="utf-8") as f:
        meta = json.load(f)
    assert meta["primary_feature_set"] == primary_key
    assert meta["random_state"] == 42
    assert meta["n_init"] == 10
    assert set(meta["feature_sets"]) == {"income_score", "age_income_score"}

    bundle = load_bundle(tmp_path / "model_bundle.joblib")
    assert bundle["features"] == meta["primary_features"]
    predict_customer(bundle, Age=30, Income=60, Score=50)
