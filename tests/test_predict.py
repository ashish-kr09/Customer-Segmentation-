"""Tests for loading a bundle and predicting new customers."""

from __future__ import annotations

import joblib
import pytest

from src.predict import (
    PredictionInputError,
    load_bundle,
    predict_customer,
)
from src.train import build_segmentation


@pytest.fixture
def seg2(clean_frame):
    return build_segmentation(
        clean_frame, ["Income", "Score"], k=3, set_key="income_score"
    )


@pytest.fixture
def bundle2(seg2):
    return seg2["bundle"]


@pytest.fixture
def saved_bundle_path(bundle2, tmp_path):
    path = tmp_path / "model_bundle.joblib"
    joblib.dump(bundle2, path)
    return path


def test_predict_returns_complete_result(bundle2):
    result = predict_customer(bundle2, Income=25, Score=20)
    assert set(result) >= {
        "cluster",
        "segment",
        "description",
        "marketing_action",
        "cluster_size",
        "cluster_percentage",
        "features_used",
        "input",
    }
    assert result["features_used"] == ["Income", "Score"]
    assert isinstance(result["cluster"], int)
    assert result["segment"]
    assert result["marketing_action"]


def test_predict_cluster_in_valid_range(bundle2):
    result = predict_customer(bundle2, Income=85, Score=80)
    assert 0 <= result["cluster"] < bundle2["k"]


def test_separated_customers_get_different_clusters(bundle2):
    low_low = predict_customer(bundle2, Income=25, Score=20)
    high_high = predict_customer(bundle2, Income=85, Score=80)
    high_low = predict_customer(bundle2, Income=88, Score=18)
    assert low_low["cluster"] != high_high["cluster"]
    assert high_high["cluster"] != high_low["cluster"]


def test_predict_accepts_extra_age_for_2d_model(bundle2):
    # Age is ignored by the Income+Score model and must not cause an error.
    result = predict_customer(bundle2, Age=30, Income=25, Score=20)
    assert result["cluster"] in range(bundle2["k"])


def test_missing_required_feature_raises(bundle2):
    with pytest.raises(PredictionInputError, match="Missing required input 'Score'"):
        predict_customer(bundle2, Income=50)


def test_non_numeric_input_raises(bundle2):
    with pytest.raises(PredictionInputError, match="must be a number"):
        predict_customer(bundle2, Income="lots", Score=50)


def test_score_out_of_range_raises(bundle2):
    with pytest.raises(PredictionInputError, match="out of the valid range"):
        predict_customer(bundle2, Income=50, Score=150)


def test_negative_age_out_of_range_raises():
    seg = build_segmentation  # import guard to keep symbol used
    # Build a 3-feature bundle to exercise Age validation.
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        {
            "Age": rng.integers(18, 70, 60),
            "Income": rng.normal(60, 20, 60).clip(15, 140),
            "Score": rng.normal(50, 25, 60).clip(1, 100),
        }
    )
    bundle = build_segmentation(df, ["Age", "Income", "Score"], k=3)["bundle"]
    with pytest.raises(PredictionInputError, match="Age"):
        predict_customer(bundle, Age=-3, Income=50, Score=50)


def test_three_feature_model_requires_age():
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(2)
    df = pd.DataFrame(
        {
            "Age": rng.integers(18, 70, 60),
            "Income": rng.normal(60, 20, 60).clip(15, 140),
            "Score": rng.normal(50, 25, 60).clip(1, 100),
        }
    )
    bundle = build_segmentation(df, ["Age", "Income", "Score"], k=3)["bundle"]
    with pytest.raises(PredictionInputError, match="Age"):
        predict_customer(bundle, Income=50, Score=50)
    result = predict_customer(bundle, Age=30, Income=50, Score=50)
    assert result["features_used"] == ["Age", "Income", "Score"]


def test_load_bundle_from_disk_and_predict(saved_bundle_path):
    bundle = load_bundle(saved_bundle_path)
    result = predict_customer(bundle, Income=85, Score=80)
    assert 0 <= result["cluster"] < bundle["k"]


def test_load_missing_bundle_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m src.train"):
        load_bundle(tmp_path / "does_not_exist.joblib")
