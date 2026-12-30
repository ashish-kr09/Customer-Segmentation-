"""Shared pytest fixtures.

The fixtures build small, clearly-synthetic frames in memory. They are ONLY
used to unit-test the code; they are never written to data/ or reported as
project results.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.preprocess import clean_data


@pytest.fixture
def raw_mall_like() -> pd.DataFrame:
    """Three well-separated income/score blobs with the real Kaggle columns."""
    rng = np.random.default_rng(7)
    centres = [(25, 20), (85, 80), (88, 18)]  # low-low, high-high, high-low
    points = np.vstack([rng.normal(c, 5, (30, 2)) for c in centres])
    n = len(points)
    return pd.DataFrame(
        {
            "CustomerID": np.arange(1, n + 1),
            "Gender": rng.choice(["Male", "Female"], n),
            "Age": rng.integers(18, 70, n),
            "Annual Income (k$)": points[:, 0].clip(15, 140).round(),
            "Spending Score (1-100)": points[:, 1].clip(1, 100).round(),
        }
    )


@pytest.fixture
def clean_frame(raw_mall_like: pd.DataFrame) -> pd.DataFrame:
    df, _ = clean_data(raw_mall_like)
    return df


@pytest.fixture
def dirty_csv(tmp_path) -> "object":
    """CSV with a duplicate row, missing age and a non-numeric score."""
    df = pd.DataFrame(
        {
            "CustomerID": [1, 2, 2, 3, 4],
            "Genre": ["M", "F", "F", "M", "F"],
            "Age": [20, 21, 21, None, 40],
            "Annual Income (k$)": [15, 16, 16, 17, 18],
            "Spending Score (1-100)": [10, 20, 20, 30, "bad"],
        }
    )
    path = tmp_path / "dirty.csv"
    df.to_csv(path, index=False)
    return path


@pytest.fixture
def wrong_columns_csv(tmp_path) -> "object":
    df = pd.DataFrame({"Name": ["Asha", "Ravi"], "Email": ["a@x.com", "r@x.com"]})
    path = tmp_path / "wrong_columns.csv"
    df.to_csv(path, index=False)
    return path


@pytest.fixture
def empty_csv(tmp_path) -> "object":
    path = tmp_path / "empty.csv"
    path.write_bytes(b"")
    return path


@pytest.fixture
def header_only_csv(tmp_path) -> "object":
    path = tmp_path / "header_only.csv"
    path.write_text(
        "CustomerID,Gender,Age,Annual Income (k$),Spending Score (1-100)\n",
        encoding="utf-8",
    )
    return path
