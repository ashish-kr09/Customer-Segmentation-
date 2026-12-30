"""Tests for loading, validating, cleaning and scaling data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.preprocess import (
    DataValidationError,
    clean_data,
    fit_scaler,
    load_raw,
    parse_csv_bytes,
    scale_with,
    standardize_columns,
)


def test_standardize_mall_column_names(raw_mall_like):
    renamed, mapping = standardize_columns(raw_mall_like)
    for col in ("CustomerID", "Gender", "Age", "Income", "Score"):
        assert col in renamed.columns
    assert mapping["Annual Income (k$)"] == "Income"
    assert mapping["Spending Score (1-100)"] == "Score"


def test_clean_dirty_csv_counts(dirty_csv):
    raw = load_raw(dirty_csv)
    clean, report = clean_data(raw)

    # 5 raw rows -> 1 exact duplicate removed -> 2 rows with missing/invalid
    # required values removed -> 2 clean rows.
    assert report["raw_rows"] == 5
    assert report["duplicate_rows_removed"] == 1
    assert report["rows_dropped_missing"] == 2
    assert report["invalid_numeric_values"]["Score"] == 1
    assert report["missing_after_coercion"]["Age"] == 1
    assert report["rename_map"].get("Genre") == "Gender"
    assert len(clean) == 2
    assert list(clean["Score"].dropna()) == [10.0, 20.0]


def test_missing_columns_raises_clear_error(wrong_columns_csv):
    raw = load_raw(wrong_columns_csv)
    with pytest.raises(DataValidationError) as exc:
        clean_data(raw)
    message = str(exc.value)
    assert "Missing required column(s)" in message
    assert "Income" in message and "Score" in message and "Age" in message
    assert "Name" in message  # lists what was actually found


def test_empty_file_raises(empty_csv):
    with pytest.raises(DataValidationError, match="empty"):
        load_raw(empty_csv)


def test_header_only_file_raises(header_only_csv):
    with pytest.raises(DataValidationError, match="no customer rows"):
        load_raw(header_only_csv)


def test_parse_uploaded_bytes():
    csv_bytes = (
        b"CustomerID,Gender,Age,Annual Income (k$),Spending Score (1-100)\n"
        b"1,M,20,15,39\n2,F,22,16,81\n"
    )
    df = parse_csv_bytes(csv_bytes, "upload.csv")
    assert df.shape == (2, 5)
    clean, _ = clean_data(df)
    assert len(clean) == 2


def test_parse_blank_only_bytes_raises():
    with pytest.raises(DataValidationError, match="blank"):
        parse_csv_bytes(b"   \n  \n", "blank.csv")


def test_scaling_zero_mean_unit_variance(clean_frame):
    X, scaler = fit_scaler(clean_frame, ["Income", "Score"])
    assert X.shape == (len(clean_frame), 2)
    assert np.allclose(X.mean(axis=0), 0.0, atol=1e-7)
    assert np.allclose(X.std(axis=0), 1.0, atol=1e-7)

    # Re-applying the fitted scaler must give the same matrix.
    X_again = scale_with(scaler, clean_frame, ["Income", "Score"])
    assert np.allclose(X, X_again)


def test_out_of_range_values_are_reported_not_dropped():
    df = pd.DataFrame(
        {"Age": [20, 200], "Income": [50, 60], "Score": [50, 150]}
    )
    clean, report = clean_data(df)
    assert len(clean) == 2  # retained, only reported
    assert report["range_violations"]["Score"] == 1
    assert report["range_violations"]["Age"] == 1


def test_clean_data_rejects_non_dataframe():
    with pytest.raises(DataValidationError):
        clean_data(None)  # type: ignore[arg-type]
