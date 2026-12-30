"""Central configuration: filesystem paths and experiment constants.

Keeping these in one place means the training script, prediction CLI,
Streamlit app and tests all use the same locations and hyper-parameters.
"""

import os
from pathlib import Path

# --- Paths -----------------------------------------------------------------
# This file lives at <project_root>/src/config.py, so the project root is the
# parent of the ``src`` directory.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = PROJECT_ROOT / "data"


def _path_from_env(var: str, default: Path) -> Path:
    """Allow tests / deployments to relocate paths via environment variables."""
    value = os.environ.get(var)
    return Path(value).expanduser() if value else default


# Default locations follow the required project structure. The environment
# overrides are used by the headless test-suite smoke tests, not by normal use.
DATA_PATH: Path = _path_from_env(
    "CUSTOMER_SEG_DATA", DATA_DIR / "Mall_Customers.csv"
)
OUTPUTS_DIR: Path = _path_from_env(
    "CUSTOMER_SEG_OUTPUTS", PROJECT_ROOT / "outputs"
)
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"
TESTS_DIR: Path = PROJECT_ROOT / "tests"

# --- Reproducible K-Means settings (required by the brief) -----------------
RANDOM_STATE: int = 42
N_INIT: int = 10
K_MIN: int = 2
K_MAX: int = 10

# --- Feature sets compared in the analysis ---------------------------------
# The classic mall segmentation uses income + spending score; the second set
# adds age to test whether demographics improve the segments.
FEATURE_SETS: dict[str, dict] = {
    "income_score": {
        "features": ["Income", "Score"],
        "label": "Annual Income + Spending Score",
        "short": "Income + Score",
    },
    "age_income_score": {
        "features": ["Age", "Income", "Score"],
        "label": "Age + Annual Income + Spending Score",
        "short": "Age + Income + Score",
    },
}

# Canonical column names used throughout the code.
CANONICAL_COLUMNS = ["CustomerID", "Gender", "Age", "Income", "Score"]
REQUIRED_COLUMNS = ("Age", "Income", "Score")
NUMERIC_COLUMNS = ("Age", "Income", "Score")

# --- Saved artifact locations ----------------------------------------------
PRIMARY_BUNDLE: Path = OUTPUTS_DIR / "model_bundle.joblib"
PRIMARY_MODEL: Path = OUTPUTS_DIR / "kmeans_model.joblib"
PRIMARY_SCALER: Path = OUTPUTS_DIR / "scaler.joblib"
PRIMARY_LABELED_CSV: Path = OUTPUTS_DIR / "segmented_customers.csv"
PRIMARY_PROFILE_CSV: Path = OUTPUTS_DIR / "segment_profiles.csv"
SELECTION_JSON: Path = OUTPUTS_DIR / "model_selection.json"

# Human-readable schema hint used in error messages.
EXPECTED_SCHEMA_HINT = (
    "Expected columns like: CustomerID, Gender, Age, "
    "'Annual Income (k$)', 'Spending Score (1-100)'."
)
