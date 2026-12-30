"""Predict the segment of a single new customer.

Loads the saved model bundle (model + scaler + profile) produced by
:mod:`src.train` and returns the cluster, human segment name, description and
the recommended marketing action.

CLI examples
------------
For the deployed (primary) model, which uses Income + Score::

    python -m src.predict --income 85 --score 80

If the primary model uses all three features::

    python -m src.predict --age 28 --income 85 --score 80

A specific bundle can be used with ``--bundle outputs/bundle_income_score.joblib``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import PRIMARY_BUNDLE  # noqa: E402

# Valid input ranges used to reject nonsensical predictions.
INPUT_RANGES: dict[str, tuple[float, float]] = {
    "Age": (1.0, 120.0),
    "Income": (0.0, 10_000_000.0),  # annual income in k$
    "Score": (0.0, 100.0),
}


class PredictionInputError(ValueError):
    """Raised when a new-customer payload is missing or out of range."""


def load_bundle(path: str | Path = PRIMARY_BUNDLE) -> dict[str, Any]:
    """Load a joblib model bundle saved by :mod:`src.train`."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"No trained model bundle found at {p}.\n"
            "Train the model first with:  python -m src.train\n"
            "(this requires data/Mall_Customers.csv). Alternatively, train a "
            "segmentation from an uploaded CSV inside the Streamlit app."
        )
    bundle = joblib.load(p)
    required_keys = {"features", "model", "scaler", "profile"}
    missing = required_keys - set(bundle)
    if missing:
        raise KeyError(f"Model bundle at {p} is missing keys: {sorted(missing)}")
    return bundle


def validate_customer(values: dict[str, Any], features: list[str]) -> pd.DataFrame:
    """Validate and shape one customer's inputs into a one-row DataFrame."""
    if not isinstance(values, dict):
        raise PredictionInputError("Customer values must be provided as a dictionary.")

    row: dict[str, float] = {}
    for feature in features:
        if feature not in values or values[feature] is None or values[feature] == "":
            raise PredictionInputError(
                f"Missing required input '{feature}' for this model "
                f"(features: {features})."
            )
        try:
            value = float(values[feature])
        except (TypeError, ValueError) as exc:
            raise PredictionInputError(
                f"'{feature}' must be a number, got {values[feature]!r}."
            ) from exc

        lo, hi = INPUT_RANGES.get(feature, (-float("inf"), float("inf")))
        if not (lo <= value <= hi):
            raise PredictionInputError(
                f"{feature}={value} is out of the valid range [{lo:g}, {hi:g}]."
            )
        row[feature] = value

    return pd.DataFrame([row], columns=list(features))


def predict_customer(bundle: dict[str, Any], **values: Any) -> dict[str, Any]:
    """Return the segment prediction for one customer.

    Extra keyword arguments that are not part of the model's feature set are
    ignored, so callers can safely pass Age even to the 2-feature model.
    """
    features = list(bundle["features"])
    X_df = validate_customer(values, features)

    # The scaler was fitted on a NumPy matrix, so transform a matrix to avoid
    # scikit-learn feature-name mismatch warnings.
    X_scaled = bundle["scaler"].transform(X_df.to_numpy(dtype=float))
    cluster = int(bundle["model"].predict(X_scaled)[0])

    profile: pd.DataFrame = bundle["profile"]
    if cluster not in profile.index:
        # Should not normally happen; guard against an empty/missing centre row.
        segment = f"Cluster {cluster}"
        description = "No profile is available for this cluster."
        action = "Review this cluster manually."
        customers = 0
        percentage = 0.0
        averages: dict[str, float] = {}
    else:
        row = profile.loc[cluster]
        segment = str(row.get("Segment", f"Cluster {cluster}"))
        description = str(row.get("Description", ""))
        action = str(row.get("MarketingAction", ""))
        customers = int(row.get("Customers", 0))
        percentage = float(row.get("Percentage", 0.0))
        averages = {}
        for col in ("Age_mean", "Income_mean", "Score_mean"):
            if col in row.index and pd.notna(row[col]):
                averages[col.replace("_mean", "").lower()] = float(row[col])

    return {
        "cluster": cluster,
        "segment": segment,
        "description": description,
        "marketing_action": action,
        "cluster_size": customers,
        "cluster_percentage": percentage,
        "cluster_averages": averages,
        "features_used": features,
        "input": {f: float(X_df.iloc[0][f]) for f in features},
    }


# ---------------------------------------------------------------------------
# Command line interface
# ---------------------------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Predict the customer segment for one new customer.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--age", type=float, default=None, help="Age in years.")
    parser.add_argument("--income", type=float, default=None,
                        help="Annual income in k$ (e.g. 85 means $85,000).")
    parser.add_argument("--score", type=float, default=None,
                        help="Spending score between 1 and 100.")
    parser.add_argument("--bundle", type=str, default=str(PRIMARY_BUNDLE),
                        help="Path to a saved model bundle (.joblib).")
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = _build_parser()
    args = parser.parse_args(argv)

    bundle = load_bundle(args.bundle)
    result = predict_customer(
        bundle, Age=args.age, Income=args.income, Score=args.score
    )

    print("\n=== Prediction ===")
    print(f"Input features : {result['features_used']}")
    print(f"Input values   : {result['input']}")
    print(f"Cluster        : {result['cluster']}")
    print(f"Segment        : {result['segment']}")
    print(f"Description    : {result['description']}")
    print(f"Marketing action: {result['marketing_action']}")
    return result


if __name__ == "__main__":
    main()
