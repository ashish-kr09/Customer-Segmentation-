"""Turn raw K-Means cluster labels into interpretable customer segments.

Every description and marketing action is derived from the *actual* cluster
averages (age / income / spending score) rather than hard-coded cluster
numbers, so the output stays correct even if K-Means re-orders cluster IDs.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

# Z-score threshold for calling a cluster "High" / "Low" vs the whole sample.
LEVEL_Z_THRESHOLD = 0.5

# Absolute age bands used as an additional, intuitive descriptor.
YOUNG_AGE = 30.0
MATURE_AGE = 52.0

ARCHETYPE_NAMES: dict[tuple[str, str], str] = {
    ("High", "High"): "Premium Enthusiasts",
    ("High", "Medium"): "Affluent Mainstream",
    ("High", "Low"): "Affluent Savers",
    ("Medium", "High"): "Core Spenders",
    ("Medium", "Medium"): "Typical Mainstream",
    ("Medium", "Low"): "Cautious Middle",
    ("Low", "High"): "Budget Enthusiasts",
    ("Low", "Medium"): "Value Seekers",
    ("Low", "Low"): "Frugal & Dormant",
}

# One concrete marketing action per (income level, spending level) archetype.
# {income} and {score} are filled with the cluster's real averages.
MARKETING_ACTIONS: dict[tuple[str, str], str] = {
    ("High", "High"): (
        "Launch a VIP loyalty tier for this high-income (~${income:.0f}k/yr), "
        "high-spending group: exclusive previews, premium bundles and referral "
        "rewards to protect and grow their spend."
    ),
    ("High", "Medium"): (
        "Cross-sell premium lines and membership perks to this affluent "
        "(~${income:.0f}k/yr), moderately-spending segment; use personalised "
        "recommendations to raise basket size."
    ),
    ("High", "Low"): (
        "Re-engage this high-income (~${income:.0f}k/yr) but cautious-spending "
        "group with quality-focused, personalised offers and private previews "
        "instead of broad discounts."
    ),
    ("Medium", "High"): (
        "Increase share of wallet for these active spenders (score ~{score:.0f}) "
        "with bundle upsells, limited-time collections and a points loyalty programme."
    ),
    ("Medium", "Medium"): (
        "Run seasonal promotions plus personalised recommendations and A/B-test "
        "categories to discover affinity and increase purchase frequency."
    ),
    ("Medium", "Low"): (
        "Use targeted discounts, product education and paired-item bundles to give "
        "this middle-income, low-spending group a clear reason to buy more often."
    ),
    ("Low", "High"): (
        "Keep this budget-conscious but enthusiastic group (score ~{score:.0f}) "
        "engaged with value bundles, flash sales, gamified coupons and reward points."
    ),
    ("Low", "Medium"): (
        "Drive trial and repeat visits with combo deals, value ranges and "
        "time-limited discounts; reward repeat purchases with stamps or points."
    ),
    ("Low", "Low"): (
        "Focus on clearance, essential-value packs and deep discounts through "
        "low-cost channels; send win-back coupons to dormant customers."
    ),
}

DEFAULT_ACTION = (
    "Run targeted promotions based on observed category preferences and measure uplift."
)


def level_from_z(z: float, threshold: float = LEVEL_Z_THRESHOLD) -> str:
    """Convert a standardised cluster mean into High / Medium / Low."""
    if np.isnan(z):
        return "Medium"
    if z >= threshold:
        return "High"
    if z <= -threshold:
        return "Low"
    return "Medium"


def age_band(mean_age: float) -> str:
    """Return an intuitive age descriptor from the cluster's mean age."""
    if mean_age is None or np.isnan(mean_age):
        return ""
    if mean_age <= YOUNG_AGE:
        return "Young"
    if mean_age >= MATURE_AGE:
        return "Mature"
    return "Mid-life"


def _population_z(cluster_mean: float, pop_mean: float, pop_std: float) -> float:
    if pop_std is None or np.isnan(pop_std) or pop_std == 0:
        return 0.0
    return (cluster_mean - pop_mean) / pop_std


def build_profiles(
    labeled_df: pd.DataFrame,
    features: list[str] | None = None,
    n_clusters: int | None = None,
) -> pd.DataFrame:
    """Aggregate clusters into a profile table with names and actions.

    Parameters
    ----------
    labeled_df:
        Cleaned customer data with an integer ``Cluster`` column.
    features:
        Modelling features (used only to note which variables drove the model).
    n_clusters:
        If given, the result is re-indexed to ``0..n_clusters-1`` so that even
        an empty K-Means centre still gets a row.

    Returns
    -------
    pandas.DataFrame
        One row per cluster, indexed by ``Cluster``.
    """
    if "Cluster" not in labeled_df.columns:
        raise ValueError("labeled_df must contain a 'Cluster' column.")

    available = [c for c in ("Age", "Income", "Score") if c in labeled_df.columns]
    if not available:
        raise ValueError("Data must contain at least one of Age/Income/Score.")

    work = labeled_df.copy()
    work["Cluster"] = work["Cluster"].astype(int)

    total = len(work)
    grouped_means = work.groupby("Cluster")[available].mean()
    counts = work.groupby("Cluster").size()

    # Population moments for relative High/Medium/Low judgements.
    pop_mean = {c: float(work[c].mean()) for c in available}
    pop_std = {c: float(work[c].std(ddof=0)) for c in available}

    cluster_ids = list(grouped_means.index)
    if n_clusters is not None:
        cluster_ids = list(range(int(n_clusters)))

    records: list[dict[str, Any]] = []
    used_names: set[str] = set()

    for cid in cluster_ids:
        if cid not in grouped_means.index:
            records.append(
                {
                    "Cluster": cid,
                    "Customers": 0,
                    "Percentage": 0.0,
                    "Age_mean": np.nan,
                    "Income_mean": np.nan,
                    "Score_mean": np.nan,
                    "Income_level": "n/a",
                    "Score_level": "n/a",
                    "Age_band": "n/a",
                    "Segment": "Unused cluster",
                    "Description": "A K-Means centre with no customers assigned to it.",
                    "MarketingAction": "No action required for this empty cluster.",
                }
            )
            continue

        means = grouped_means.loc[cid]
        n_customers = int(counts.loc[cid])
        pct = 100.0 * n_customers / total if total else 0.0

        income = float(means["Income"]) if "Income" in means.index else np.nan
        score = float(means["Score"]) if "Score" in means.index else np.nan
        age = float(means["Age"]) if "Age" in means.index else np.nan

        income_z = _population_z(income, pop_mean.get("Income", np.nan), pop_std.get("Income", np.nan))
        score_z = _population_z(score, pop_mean.get("Score", np.nan), pop_std.get("Score", np.nan))
        income_level = level_from_z(income_z) if not np.isnan(income) else "Medium"
        score_level = level_from_z(score_z) if not np.isnan(score) else "Medium"
        band = age_band(age)

        base_name = ARCHETYPE_NAMES.get((income_level, score_level), "Mixed Profile")
        name = f"{band} {base_name}".strip() if band else base_name
        if name in used_names:
            # Guarantee unique segment labels even when k exceeds archetypes.
            name = f"{name} (Cluster {cid})"
        used_names.add(name)

        desc_parts: list[str] = []
        if not np.isnan(age):
            desc_parts.append(f"average age {age:.1f} years")
        if not np.isnan(income):
            desc_parts.append(f"average income ${income:.1f}k/year")
        if not np.isnan(score):
            desc_parts.append(f"average spending score {score:.1f}/100")
        description = (
            "This segment has "
            + ", ".join(desc_parts)
            + f". It contains {n_customers} customers ({pct:.1f}% of the dataset)."
        )

        template = MARKETING_ACTIONS.get((income_level, score_level), DEFAULT_ACTION)
        try:
            action = template.format(
                income=income if not np.isnan(income) else 0.0,
                score=score if not np.isnan(score) else 0.0,
                age=age if not np.isnan(age) else 0.0,
            )
        except (KeyError, IndexError, ValueError):
            action = DEFAULT_ACTION

        record: dict[str, Any] = {
            "Cluster": cid,
            "Customers": n_customers,
            "Percentage": round(pct, 2),
            "Income_level": income_level,
            "Score_level": score_level,
            "Age_band": band or "Middle",
            "Segment": name,
            "Description": description,
            "MarketingAction": action,
        }
        if "Age" in available:
            record["Age_mean"] = round(age, 2)
        if "Income" in available:
            record["Income_mean"] = round(income, 2)
        if "Score" in available:
            record["Score_mean"] = round(score, 2)
        records.append(record)

    profile = pd.DataFrame(records).set_index("Cluster")

    # Order columns for readability.
    preferred = [
        "Segment",
        "Customers",
        "Percentage",
        "Age_mean",
        "Income_mean",
        "Score_mean",
        "Age_band",
        "Income_level",
        "Score_level",
        "Description",
        "MarketingAction",
    ]
    cols = [c for c in preferred if c in profile.columns] + [
        c for c in profile.columns if c not in preferred
    ]
    return profile[cols]
