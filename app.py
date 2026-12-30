"""Customer Segmentation — Streamlit dashboard.

Run locally from the project root::

    streamlit run app.py

The dashboard works in two ways:

1. **Trained model** — if ``outputs/model_bundle.joblib`` exists (produced by
   ``python -m src.train`` on the real ``data/Mall_Customers.csv``), the
   Overview and Predict tabs show the real trained segments.
2. **Upload & Segment** — upload any CSV with the required columns; the app
   validates it, trains/segments in-session (no files are required on disk),
   shows plots and profiles, lets you predict from that model and download
   the labelled CSV.

Wrong columns and empty files produce clear on-screen errors rather than
tracebacks.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # non-interactive backend: safe under Streamlit/headless tests
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

# Make ``src`` importable when Streamlit runs this file directly.
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    DATA_PATH,
    FEATURE_SETS,
    OUTPUTS_DIR,
    PRIMARY_BUNDLE,
    PRIMARY_LABELED_CSV,
    PRIMARY_PROFILE_CSV,
    SELECTION_JSON,
)
from src.predict import PredictionInputError, load_bundle, predict_customer  # noqa: E402
from src.preprocess import (  # noqa: E402
    DataValidationError,
    check_feature_columns,
    clean_data,
    format_report,
    parse_csv_bytes,
)
from src.train import build_segmentation  # noqa: E402

st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="🛍️",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_default_dataset():
    """Return (clean_df, report, error_message) for data/Mall_Customers.csv."""
    try:
        from src.preprocess import load_and_clean

        df, report = load_and_clean(DATA_PATH)
        return df, report, None
    except Exception as exc:  # noqa: BLE001 - surfaced in the UI
        return None, None, str(exc)


@st.cache_resource(show_spinner=False)
def _cached_bundle(path_str: str):
    """Cache the deserialised joblib bundle keyed by its path."""
    return load_bundle(path_str)


def get_saved_bundle():
    """Load the primary trained bundle, or None if it is missing/unreadable."""
    if not PRIMARY_BUNDLE.exists():
        return None
    try:
        return _cached_bundle(str(PRIMARY_BUNDLE))
    except Exception as exc:  # noqa: BLE001 - surfaced in the UI, not a traceback
        st.error(f"The saved model could not be loaded: {exc}")
        return None


def load_selection() -> dict | None:
    if SELECTION_JSON.exists():
        try:
            return json.loads(SELECTION_JSON.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
    return None


def show_output_image(filename: str, caption: str | None = None) -> None:
    path = OUTPUTS_DIR / filename
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.caption(f"_(plot not found: outputs/{filename})_")


# ---------------------------------------------------------------------------
# Shared rendering helpers
# ---------------------------------------------------------------------------
def render_profile_table(profile: pd.DataFrame) -> None:
    display = profile.reset_index()
    st.dataframe(display, hide_index=True)


def render_segment_expanders(profile: pd.DataFrame) -> None:
    for cluster_id, row in profile.iterrows():
        means = []
        for col, label in (
            ("Age_mean", "Avg age"),
            ("Income_mean", "Avg income (k$)"),
            ("Score_mean", "Avg score"),
        ):
            if col in row.index and pd.notna(row[col]):
                means.append(f"{label}: **{row[col]:.1f}**")
        title = (
            f"Cluster {cluster_id} · {row['Segment']} — "
            f"{int(row['Customers'])} customers ({row['Percentage']:.1f}%)"
        )
        with st.expander(title):
            if means:
                st.markdown("　|　".join(means))
            st.markdown(f"**Description:** {row['Description']}")
            st.markdown(f"**🎯 Marketing action:** {row['MarketingAction']}")


def render_cluster_and_profile_plots(result: dict, key_prefix: str) -> None:
    from src.plots import plot_clusters, plot_profile_bars

    features = result["features"]
    fig = plot_clusters(
        result["labeled"],
        result["labels"],
        features,
        result["model"],
        result["scaler"],
        X_scaled=result["X"],
    )
    st.pyplot(fig)
    plt.close(fig)

    fig = plot_profile_bars(result["profile"])
    st.pyplot(fig)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Tab 1: trained model overview
# ---------------------------------------------------------------------------
def render_overview() -> None:
    st.header("📊 Trained model & dataset")
    bundle = get_saved_bundle()
    selection = load_selection()

    if bundle is None:
        st.info(
            "No trained model is available in `outputs/` yet. You can either "
            "train on the real dataset below, or go to the **Upload & Segment** "
            "tab to segment a CSV right now."
        )
        if DATA_PATH.exists():
            st.success(f"Found dataset at `{DATA_PATH}`.")
            if st.button("🚀 Train both feature sets now", type="primary"):
                from src.train import main as train_main

                try:
                    with st.spinner("Training k=2..10 for both feature sets..."):
                        train_main()
                except DataValidationError as exc:
                    st.error(f"Training stopped because the dataset is invalid:\n\n{exc}")
                except Exception as exc:  # noqa: BLE001 - keep dashboard alive
                    st.error(f"Training failed: {exc}")
                else:
                    st.cache_data.clear()
                    st.cache_resource.clear()
                    st.success("Training complete — the dashboard is up to date.")
                    st.rerun()
        else:
            st.warning(
                f"**`Mall_Customers.csv` not found at** `{DATA_PATH}`.\n\n"
                "Place the Kaggle Mall Customers CSV there and run "
                "`python -m src.train`, or simply upload any compatible CSV in "
                "the **Upload & Segment** tab.\n\n"
                "Expected columns: `CustomerID, Gender, Age, "
                "Annual Income (k$), Spending Score (1-100)`."
            )
        return

    # ---- Model summary ----------------------------------------------------
    features = bundle["features"]
    k = bundle["k"]
    silhouette = bundle.get("silhouette", float("nan"))
    elbow_k = bundle.get("elbow_k")
    feature_label = bundle.get("feature_label", ", ".join(features))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Deployed feature set", feature_label)
    c2.metric("Number of segments (k)", k)
    c3.metric("Silhouette score", f"{silhouette:.3f}" if pd.notna(silhouette) else "n/a")
    c4.metric("Geometric elbow k", elbow_k if elbow_k is not None else "n/a")

    st.caption(bundle.get("selection_rule", ""))

    # ---- Segment profiles -------------------------------------------------
    st.subheader("Segment profiles (from actual averages)")
    profile = bundle["profile"]
    render_profile_table(profile)
    render_segment_expanders(profile)

    # ---- Primary plots ----------------------------------------------------
    st.subheader("Cluster visualisation")
    primary_key = selection.get("primary_feature_set") if selection else None
    if primary_key and primary_key in selection.get("feature_sets", {}):
        paths = selection["feature_sets"][primary_key].get("paths", {})
        show_output_image(paths.get("cluster_plot", ""), "Cluster plot")
        show_output_image(paths.get("elbow_plot", ""), "Elbow & silhouette")
        show_output_image(paths.get("profile_plot", ""), "Profile averages")
    else:
        st.caption("Detailed plot files are listed in the outputs/ folder.")

    # ---- EDA --------------------------------------------------------------
    st.subheader("Exploratory data analysis")
    show_output_image("eda_distributions.png", "Distributions of Age, Income and Score")
    show_output_image("eda_relationships.png", "Relationships between attributes")

    # ---- Comparison of both feature sets ---------------------------------
    if selection:
        st.subheader("Comparison of feature sets")
        rows = []
        for key, info in selection["feature_sets"].items():
            rows.append(
                {
                    "Feature set": info["label"],
                    "Chosen k": info["chosen_k"],
                    "Elbow k": info["elbow_k"],
                    "Silhouette at chosen k": round(info["silhouette_at_chosen_k"], 4),
                    "Best silhouette": round(info["best_silhouette"], 4),
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True)

        for key, info in selection["feature_sets"].items():
            with st.expander(f"Details for {info['label']}"):
                paths = info.get("paths", {})
                metrics_path = OUTPUTS_DIR / paths.get("metrics_csv", "")
                if metrics_path.exists():
                    st.dataframe(pd.read_csv(metrics_path), hide_index=True)
                show_output_image(paths.get("elbow_plot", ""), f"Elbow/silhouette — {key}")
                show_output_image(paths.get("cluster_plot", ""), f"Clusters — {key}")

    # ---- Source data + download ------------------------------------------
    st.subheader("Source data & download")
    df, report, error = load_default_dataset()
    if error:
        st.warning(f"Could not reload {DATA_PATH.name}: {error}")
    elif df is not None:
        st.dataframe(df.head(100), hide_index=True)
        with st.expander("Data quality report"):
            st.code(format_report(report), language="text")

    if PRIMARY_LABELED_CSV.exists():
        st.download_button(
            "⬇️ Download segmented_customers.csv",
            data=PRIMARY_LABELED_CSV.read_bytes(),
            file_name="segmented_customers.csv",
            mime="text/csv",
            type="primary",
        )
    if PRIMARY_PROFILE_CSV.exists():
        st.download_button(
            "⬇️ Download segment_profiles.csv",
            data=PRIMARY_PROFILE_CSV.read_bytes(),
            file_name="segment_profiles.csv",
            mime="text/csv",
        )


# ---------------------------------------------------------------------------
# Tab 2: upload and segment
# ---------------------------------------------------------------------------
def render_upload() -> None:
    st.header("📤 Upload a CSV and segment customers")
    st.markdown(
        "Upload a customer CSV with at least **Income** and **Spending Score** "
        "columns (Age is needed for the 3-feature model). Column names like "
        "`Annual Income (k$)` and `Spending Score (1-100)` are recognised "
        "automatically."
    )

    uploaded = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        accept_multiple_files=False,
        help="The file is processed in this session and is not stored on the server.",
    )

    if uploaded is None:
        # Clear any stale result if the user removes the file.
        st.session_state.pop("upload_result", None)
        st.session_state.pop("upload_name", None)
        st.info("👆 Upload a CSV to begin. You can also use the included Mall Customers file.")
        return

    # ---- Parse + validate -------------------------------------------------
    try:
        raw_df = parse_csv_bytes(uploaded.getvalue(), uploaded.name)
        clean_df, report = clean_data(raw_df, required=("Income", "Score"))
    except DataValidationError as exc:
        st.error(f"**Could not use this file:**\n\n{exc}")
        return
    except Exception as exc:  # noqa: BLE001
        st.error(f"Unexpected error while reading the file: {exc}")
        return

    st.success(
        f"Loaded **{uploaded.name}**: {report['raw_rows']} rows → "
        f"{report['rows_after_cleaning']} clean rows."
    )

    q1, q2, q3 = st.columns(3)
    q1.metric("Duplicate rows removed", report["duplicate_rows_removed"])
    q2.metric("Rows dropped (missing/invalid)", report["rows_dropped_missing"])
    q3.metric("Clean rows used", report["rows_after_cleaning"])

    if report["invalid_numeric_values"] and any(report["invalid_numeric_values"].values()):
        st.warning(
            "Some non-numeric values were treated as missing: "
            f"{report['invalid_numeric_values']}"
        )
    if report["range_violations"] and any(report["range_violations"].values()):
        st.warning(
            "Some values fall outside expected ranges (kept, but check them): "
            f"{report['range_violations']}"
        )

    with st.expander("Preview cleaned data (first 100 rows)"):
        st.dataframe(clean_df.head(100), hide_index=True)
    with st.expander("Full data-quality report"):
        st.code(format_report(report), language="text")

    # ---- Feature set + k controls ----------------------------------------
    feature_options: dict[str, str] = {"income_score": FEATURE_SETS["income_score"]["label"]}
    age_available = "Age" in clean_df.columns and clean_df["Age"].notna().any()
    if age_available:
        feature_options["age_income_score"] = FEATURE_SETS["age_income_score"]["label"]
    else:
        st.warning(
            "No usable **Age** column found, so only the Income + Score model "
            "is available. Add an Age column to try the 3-feature model."
        )

    selected_set = st.radio(
        "Feature set",
        options=list(feature_options.keys()),
        format_func=lambda key: feature_options[key],
        key="upload_feature_set",
    )
    features = FEATURE_SETS[selected_set]["features"]

    model_df = clean_df
    dropped_age = 0
    if "Age" in features and "Age" in model_df.columns:
        before = len(model_df)
        model_df = model_df.dropna(subset=["Age"])
        dropped_age = before - len(model_df)
        if dropped_age:
            st.warning(f"Dropped {dropped_age} row(s) with missing Age for this model.")
    try:
        check_feature_columns(model_df, features)
    except DataValidationError as exc:
        st.error(str(exc))
        return

    k_mode = st.radio(
        "Number of clusters (k)",
        options=["auto", "manual"],
        format_func=lambda m: "Auto — best silhouette over k=2..10"
        if m == "auto"
        else "Manual — choose k",
        horizontal=True,
        key="upload_k_mode",
    )
    manual_k = None
    if k_mode == "manual":
        manual_k = st.slider("Select k", min_value=2, max_value=10, value=5, step=1)

    if len(model_df) < 6:
        st.error(
            "Only "
            f"{len(model_df)} usable rows remain — K-Means needs more data "
            "(at least ~6 rows, ideally 50+) to form meaningful segments."
        )
        return

    # ---- Segment ----------------------------------------------------------
    try:
        with st.spinner("Fitting K-Means and building profiles..."):
            result = build_segmentation(
                model_df, features, k=manual_k, set_key=selected_set
            )
        result["bundle"]["feature_label"] = feature_options[selected_set]
        st.session_state["upload_result"] = result
        st.session_state["upload_name"] = uploaded.name
    except Exception as exc:  # noqa: BLE001
        st.error(f"Segmentation failed: {exc}")
        return

    chosen_k = result["selected_k"]
    st.success(
        f"Segmented **{len(model_df)}** customers into **{chosen_k}** clusters "
        f"(silhouette {result['chosen_silhouette']:.3f})."
    )
    if manual_k is None:
        st.caption(
            f"k was chosen automatically as {chosen_k} (highest silhouette). "
            f"The geometric elbow is at k={result['elbow_k']}. The elbow and "
            "silhouette curves are shown below."
        )
    else:
        st.caption(
            f"Using your manual k={chosen_k}. For reference, the automatic "
            f"best-silhouette k is {result['auto_k']} and the geometric elbow "
            f"is k={result['elbow_k']}."
        )

    # ---- Model-selection chart -------------------------------------------
    from src.plots import plot_elbow_silhouette

    fig = plot_elbow_silhouette(
        result["metrics"],
        result["elbow_k"],
        chosen_k,
        feature_label=feature_options[selected_set],
    )
    st.pyplot(fig)
    plt.close(fig)

    # ---- Cluster plot + profiles ------------------------------------------
    render_cluster_and_profile_plots(result, key_prefix="upload")

    st.subheader("Segment profiles")
    render_profile_table(result["profile"])
    render_segment_expanders(result["profile"])

    # ---- Downloads --------------------------------------------------------
    st.subheader("Download results")
    labeled_csv = result["labeled"].to_csv(index=False).encode("utf-8-sig")
    profile_csv = result["profile"].to_csv().encode("utf-8-sig")
    d1, d2 = st.columns(2)
    d1.download_button(
        "⬇️ Download segmented customers (CSV)",
        data=labeled_csv,
        file_name="segmented_customers.csv",
        mime="text/csv",
        type="primary",
    )
    d2.download_button(
        "⬇️ Download segment profiles (CSV)",
        data=profile_csv,
        file_name="segment_profiles.csv",
        mime="text/csv",
    )
    st.caption(
        "This segmentation is also available in the **Predict a customer** tab "
        "for the rest of this session."
    )


# ---------------------------------------------------------------------------
# Tab 3: predict a single customer
# ---------------------------------------------------------------------------
def render_predict() -> None:
    st.header("🎯 Predict a new customer's segment")

    saved_bundle = get_saved_bundle()
    upload_result = st.session_state.get("upload_result")

    sources: dict[str, dict] = {}
    if saved_bundle is not None:
        sources["Trained model from outputs/"] = saved_bundle
    if upload_result is not None:
        name = st.session_state.get("upload_name", "uploaded CSV")
        sources[f"Current upload: {name}"] = upload_result["bundle"]

    if not sources:
        st.info(
            "No model is available yet. Train on the Mall Customers dataset "
            "(**Overview** tab) or segment an uploaded CSV (**Upload & Segment** "
            "tab); then return here to score a single customer."
        )
        return

    if len(sources) == 1:
        source_name = next(iter(sources))
        bundle = sources[source_name]
        st.caption(f"Using model: {source_name}")
    else:
        source_name = st.radio("Model to use", options=list(sources.keys()))
        bundle = sources[source_name]

    features = list(bundle["features"])
    st.caption(
        f"Model features: **{', '.join(features)}** · k={bundle['k']} · "
        f"silhouette={bundle.get('silhouette', float('nan')):.3f}"
        if pd.notna(bundle.get("silhouette", float("nan")))
        else f"Model features: {', '.join(features)} · k={bundle['k']}"
    )

    with st.form("predict_form"):
        values: dict[str, float] = {}
        cols = st.columns(len(features))
        defaults = {"Age": 30, "Income": 60.0, "Score": 50}
        for col, feature in zip(cols, features):
            with col:
                if feature == "Age":
                    values["Age"] = st.number_input(
                        "Age (years)", min_value=1, max_value=120,
                        value=defaults["Age"], step=1,
                    )
                elif feature == "Income":
                    values["Income"] = st.number_input(
                        "Annual income (k$)", min_value=0.0, max_value=10_000_000.0,
                        value=defaults["Income"], step=1.0,
                        help="e.g. 85 means $85,000 per year.",
                    )
                elif feature == "Score":
                    values["Score"] = st.number_input(
                        "Spending score (1-100)", min_value=0, max_value=100,
                        value=defaults["Score"], step=1,
                    )
                else:
                    values[feature] = st.number_input(feature, value=0.0)
        submitted = st.form_submit_button("Predict segment", type="primary")

    if submitted:
        try:
            result = predict_customer(bundle, **values)
        except PredictionInputError as exc:
            st.error(str(exc))
            return

        st.success(
            f"Predicted **Cluster {result['cluster']}** → "
            f"**{result['segment']}**"
        )
        m1, m2 = st.columns(2)
        m1.metric("Customers in this segment", result["cluster_size"])
        m2.metric("Share of model base", f"{result['cluster_percentage']:.1f}%")

        if result["cluster_averages"]:
            avg = result["cluster_averages"]
            avg_text = " · ".join(f"{k}: {v:.1f}" for k, v in avg.items())
            st.caption(f"Segment averages — {avg_text}")

        st.markdown(f"**Description:** {result['description']}")
        st.info(f"**🎯 Recommended marketing action:** {result['marketing_action']}")


# ---------------------------------------------------------------------------
# Page shell
# ---------------------------------------------------------------------------
def main() -> None:
    st.title("🛍️ Customer Segmentation")
    st.markdown(
        "Group customers by **income, spending behaviour and age** with "
        "K-Means clustering. Compare two feature sets, inspect data quality, "
        "explore segment profiles and predict new customers."
    )

    with st.sidebar:
        st.header("🛍️ Customer Segmentation")
        st.markdown("Unsupervised learning with **K-Means** · scikit-learn")
        st.divider()
        st.markdown("**Pipeline status**")
        if DATA_PATH.exists():
            st.success(f"Dataset found\n\n`{DATA_PATH.name}`")
        else:
            st.warning("Dataset missing\n\nAdd `data/Mall_Customers.csv`")
        if PRIMARY_BUNDLE.exists():
            st.success("Trained model found in `outputs/`")
        else:
            st.info("No trained model yet — use Upload or run `src.train`")
        st.divider()
        st.markdown(
            "⚠️ **Limitation:** the dataset has no purchase history, so the "
            "Spending Score is used as the measure of purchasing behaviour."
        )
        st.caption("Random state 42 · n_init 10 · k compared from 2 to 10")

    tab_overview, tab_upload, tab_predict = st.tabs(
        ["📊 Overview & Trained Model", "📤 Upload & Segment", "🎯 Predict Customer"]
    )
    with tab_overview:
        render_overview()
    with tab_upload:
        render_upload()
    with tab_predict:
        render_predict()


if __name__ == "__main__":
    main()
