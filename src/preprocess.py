"""Load, validate, clean and scale customer data.

The module is deliberately defensive because the Streamlit app lets users
upload arbitrary CSV files.  Every user-facing problem is raised as
:class:`DataValidationError` with a clear, actionable message instead of a
low-level pandas traceback.

Typical usage
-------------
>>> from src.preprocess import load_and_clean, fit_scaler
>>> df, report = load_and_clean("data/Mall_Customers.csv")
>>> X, scaler = fit_scaler(df, ["Income", "Score"])
"""

from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Allow ``python src/preprocess.py`` as well as ``python -m src.preprocess``.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import (  # noqa: E402
    DATA_PATH,
    EXPECTED_SCHEMA_HINT,
    NUMERIC_COLUMNS,
    REQUIRED_COLUMNS,
)


class DataValidationError(ValueError):
    """Raised when an uploaded/source CSV cannot be used for segmentation."""


# ---------------------------------------------------------------------------
# Column-name standardisation
# ---------------------------------------------------------------------------
def standardize_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Map the many variants of the Mall Customers schema to canonical names.

    Canonical names: ``CustomerID, Gender, Age, Income, Score``.

    Returns the renamed DataFrame and a ``{original_name: canonical_name}``
    mapping (only columns that were actually renamed are included).
    """
    rename: dict[str, str] = {}
    for col in df.columns:
        original = str(col)
        c = original.strip().lower()
        c_compact = c.replace(" ", "").replace("_", "").replace("-", "")

        if c in ("customerid", "customer id", "customer_id", "id") or c_compact == "customerid":
            rename[col] = "CustomerID"
        elif "gender" in c or "genre" in c or c in ("sex",):
            rename[col] = "Gender"
        elif "age" in c:
            rename[col] = "Age"
        elif "income" in c or "salary" in c or "annual" in c:
            rename[col] = "Income"
        elif "spending" in c or "score" in c:
            rename[col] = "Score"

    renamed = df.rename(columns=rename)
    mapping = {str(k): v for k, v in rename.items()}
    return renamed, mapping


def validate_required_columns(
    df: pd.DataFrame, required: Iterable[str] = REQUIRED_COLUMNS
) -> None:
    """Raise :class:`DataValidationError` if any required column is absent."""
    required = tuple(required)
    missing = [c for c in required if c not in df.columns]
    if missing:
        found = ", ".join(str(c) for c in df.columns) or "(no columns)"
        raise DataValidationError(
            "Missing required column(s): "
            + ", ".join(missing)
            + ".\n\nColumns found in the file: "
            + found
            + ".\n\n"
            + EXPECTED_SCHEMA_HINT
        )


def check_feature_columns(df: pd.DataFrame, features: Iterable[str]) -> None:
    """Validate that the exact feature columns used for modelling exist."""
    features = list(features)
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise DataValidationError(
            "The selected feature set needs column(s) "
            + ", ".join(missing)
            + ", which are not available after cleaning. "
            + EXPECTED_SCHEMA_HINT
        )


# ---------------------------------------------------------------------------
# Reading / parsing
# ---------------------------------------------------------------------------
def parse_csv_bytes(data: bytes | str | None, filename: str = "uploaded file") -> pd.DataFrame:
    """Parse CSV bytes (as uploaded by Streamlit) into a DataFrame.

    Handles empty files, blank-only files, encoding quirks and malformed CSV
    by raising :class:`DataValidationError` with a friendly message.
    """
    if data is None:
        raise DataValidationError("No file was provided. Please choose a .csv file.")

    if isinstance(data, str):
        data = data.encode("utf-8")

    if len(data) == 0:
        raise DataValidationError(
            f"'{filename}' is empty (0 bytes). Please upload a CSV that contains "
            "a header row and at least one customer record."
        )

    text: str | None = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if text is None:  # pragma: no cover - latin-1 decodes every byte
        raise DataValidationError(f"'{filename}' could not be decoded as text.")

    if not text.strip():
        raise DataValidationError(
            f"'{filename}' contains only blank lines. Please upload a populated CSV."
        )

    try:
        df = pd.read_csv(io.StringIO(text))
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError(
            f"'{filename}' has no CSV columns or rows. Please upload a valid CSV."
        ) from exc
    except pd.errors.ParserError as exc:
        raise DataValidationError(
            f"'{filename}' is not a well-formed CSV and could not be parsed. "
            f"Details: {exc}"
        ) from exc

    if df.shape[1] == 0:
        raise DataValidationError(f"'{filename}' does not contain any columns.")
    if df.shape[0] == 0:
        raise DataValidationError(
            f"'{filename}' has a header but no customer rows. "
            "Add at least one data row and try again."
        )
    return df


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read a CSV from disk with the same validation as an upload."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"Dataset not found at {p}. Place Mall_Customers.csv in the data/ folder "
            "or pass a valid path."
        )
    return parse_csv_bytes(p.read_bytes(), p.name)


# ---------------------------------------------------------------------------
# Cleaning + data-quality reporting
# ---------------------------------------------------------------------------
def _series_stats(s: pd.Series) -> dict[str, float]:
    return {
        "count": int(s.count()),
        "mean": float(s.mean()),
        "std": float(s.std(ddof=1)) if s.count() > 1 else 0.0,
        "min": float(s.min()),
        "25%": float(s.quantile(0.25)),
        "50%": float(s.median()),
        "75%": float(s.quantile(0.75)),
        "max": float(s.max()),
    }


def clean_data(
    df: pd.DataFrame,
    required: Iterable[str] = REQUIRED_COLUMNS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Standardise names, validate, coerce numerics, de-duplicate and drop NaNs.

    Returns
    -------
    clean_df : DataFrame
        Cleaned data with canonical column names and a reset index.
    report : dict
        Machine-readable data-quality report (used by the CLI, app and README).
    """
    if df is None or not isinstance(df, pd.DataFrame):
        raise DataValidationError("No tabular data was supplied.")
    if df.shape[1] == 0:
        raise DataValidationError("The file does not contain any columns.")

    required = tuple(required)
    raw_rows = int(len(df))
    original_columns = [str(c) for c in df.columns]

    df = df.copy()
    df, rename_map = standardize_columns(df)
    validate_required_columns(df, required)

    # Coerce the known numeric columns. Non-numeric junk becomes NaN and is
    # counted so the caller can warn the user.
    numeric_present = [c for c in NUMERIC_COLUMNS if c in df.columns]
    invalid_numeric: dict[str, int] = {}
    for col in numeric_present:
        non_null_before = int(df[col].notna().sum())
        coerced = pd.to_numeric(df[col], errors="coerce")
        invalid_numeric[col] = int(non_null_before - int(coerced.notna().sum()))
        df[col] = coerced

    missing_after_coercion = {
        c: int(df[c].isna().sum()) for c in required if c in df.columns
    }

    duplicate_rows = int(df.duplicated().sum())
    df = df.drop_duplicates()

    rows_before_dropna = int(len(df))
    df = df.dropna(subset=list(required))
    rows_dropped_missing = rows_before_dropna - int(len(df))

    # Range sanity checks (reported, never silently clipped).
    range_rules = {"Age": (0, 120), "Income": (0, 10_000_000), "Score": (0, 100)}
    range_violations: dict[str, int] = {}
    for col, (lo, hi) in range_rules.items():
        if col in df.columns:
            range_violations[col] = int(((df[col] < lo) | (df[col] > hi)).sum())

    df = df.reset_index(drop=True)

    stats = {col: _series_stats(df[col]) for col in numeric_present if len(df)}

    report: dict[str, Any] = {
        "raw_rows": raw_rows,
        "raw_columns": original_columns,
        "rename_map": rename_map,
        "required_columns": list(required),
        "rows_after_cleaning": int(len(df)),
        "duplicate_rows_removed": duplicate_rows,
        "rows_dropped_missing": rows_dropped_missing,
        "missing_after_coercion": missing_after_coercion,
        "invalid_numeric_values": invalid_numeric,
        "range_violations": range_violations,
        "numeric_summary": stats,
    }
    return df, report


def load_and_clean(
    path: str | Path,
    required: Iterable[str] = REQUIRED_COLUMNS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Convenience: read a CSV from disk and clean it."""
    raw = load_raw(path)
    return clean_data(raw, required=required)


def format_report(report: dict[str, Any]) -> str:
    """Render a quality report as readable text (for CLI / logs)."""
    lines = []
    lines.append("Data quality report")
    lines.append("=" * 60)
    lines.append(f"Raw rows               : {report['raw_rows']}")
    lines.append(f"Raw columns            : {report['raw_columns']}")
    if report["rename_map"]:
        lines.append("Column name mapping    :")
        for old, new in report["rename_map"].items():
            lines.append(f"    {old!r:35s} -> {new}")
    lines.append(f"Rows after cleaning    : {report['rows_after_cleaning']}")
    lines.append(f"Duplicate rows removed : {report['duplicate_rows_removed']}")
    lines.append(f"Rows dropped (missing) : {report['rows_dropped_missing']}")
    lines.append(f"Missing (after coerce) : {report['missing_after_coercion']}")
    lines.append(f"Invalid numeric values : {report['invalid_numeric_values']}")
    lines.append(f"Out-of-range values    : {report['range_violations']}")
    if report["numeric_summary"]:
        lines.append("")
        lines.append("Numeric summary (clean data):")
        summary_df = pd.DataFrame(report["numeric_summary"]).T
        lines.append(summary_df.round(2).to_string())
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Scaling
# ---------------------------------------------------------------------------
def fit_scaler(
    df: pd.DataFrame, features: list[str]
) -> tuple[np.ndarray, StandardScaler]:
    """Fit a :class:`StandardScaler` on ``features`` and return scaled X."""
    check_feature_columns(df, features)
    scaler = StandardScaler()
    X = scaler.fit_transform(df[features].to_numpy(dtype=float))
    return X, scaler


def scale_with(scaler: StandardScaler, df: pd.DataFrame, features: list[str]) -> np.ndarray:
    """Apply an already-fitted scaler (used for prediction / uploads)."""
    check_feature_columns(df, features)
    return scaler.transform(df[features].to_numpy(dtype=float))


def main() -> None:
    """CLI: inspect and report data quality for the default dataset."""
    print(f"Looking for dataset at: {DATA_PATH}")
    df, report = load_and_clean(DATA_PATH)
    print(format_report(report))
    print("\nFirst 5 cleaned rows:")
    print(df.head().to_string(index=False))


if __name__ == "__main__":
    main()
