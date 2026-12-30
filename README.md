# 🛍️ Customer Segmentation with K-Means

Group mall customers by **purchasing behaviour, income and spending patterns** using unsupervised learning. The project compares two feature sets, selects `k` with the elbow method and silhouette scores, turns clusters into plain-language segments with marketing actions, and ships an interactive Streamlit dashboard plus a Google-Colab-compatible notebook.

---

## 1. Problem

The marketing team wants to understand its customers without pre-existing labels. Given age, annual income and a spending score, the goal is to:

1. discover natural customer groups with **K-Means**;
2. determine a defensible number of clusters `k`;
3. compare **Income + Spending Score** against **Age + Income + Spending Score**;
4. describe every segment from its **actual averages** and recommend **one marketing action per segment**;
5. expose the model through a dashboard that accepts new CSV uploads and scores individual customers.

> **Data limitation (important):** the dataset contains **no purchase history** — no transactions, categories, frequency, recency or revenue. The **Spending Score (1–100)** is therefore used as the measure of purchasing behaviour. It is a precomputed score, so the segments describe income/spending-score patterns, not verified product purchases. Validate any campaign with real transaction data.

---

## 2. Dataset

**File:** `data/Mall_Customers.csv` — the Kaggle *Mall Customer Segmentation Data* dataset (200 customers).

| Kaggle column | Canonical name used in code | Meaning |
|---|---|---|
| `CustomerID` | `CustomerID` | Unique customer identifier |
| `Gender` (sometimes `Genre`) | `Gender` | Customer gender |
| `Age` | `Age` | Age in years |
| `Annual Income (k$)` | `Income` | Annual income in thousands of dollars |
| `Spending Score (1-100)` | `Score` | Mall-assigned spending behaviour score (1–100) |

Only `Age`, `Income` and `Score` are used for clustering. `CustomerID` and `Gender` are kept for reporting.

**Data-quality checks performed automatically** (`src/preprocess.py`):

- required-column validation with a clear error listing the columns actually found;
- empty / blank / header-only / malformed CSV detection;
- column-name normalisation (tolerates `Genre`, `Annual Income (k$)`, `Spending Score (1-100)`, …);
- numeric coercion of `Age / Income / Score` (non-numeric values become missing and are counted);
- duplicate-row removal;
- missing-value removal on required columns;
- range checks (`Score` 0–100, `Age` 0–120, non-negative income) — violations are **reported**, not silently altered;
- summary statistics for every numeric column.

Run the quality report directly:

```powershell
.\.venv\Scripts\python.exe -m src.preprocess
```

---

## 3. Method

### 3.1 Preprocessing
1. Load and validate the CSV.
2. Standardise column names.
3. Coerce numeric fields, remove duplicates and rows missing required values.
4. Scale features with **`StandardScaler`** so income (k$) does not dominate the score.

### 3.2 Feature sets compared
| Key | Features | Rationale |
|---|---|---|
| `income_score` | `Income`, `Score` | The classic income-vs-spending segmentation; directly actionable and easy to plot in 2D. |
| `age_income_score` | `Age`, `Income`, `Score` | Tests whether demographics improve separation. Plotted with **PCA** to 2 components. |

### 3.3 Choosing `k`
For **each** feature set, K-Means is fitted for **`k = 2 … 10`** with the required settings:

```python
KMeans(n_clusters=k, random_state=42, n_init=10)
```

Two diagnostics are recorded for every `k`:

- **Elbow / inertia** — within-cluster sum of squares; a geometric elbow (point of maximum distance from the first-to-last chord of the inertia curve) is computed as a reproducible approximation of the visual bend.
- **Silhouette score** — higher is better (range −1…1).

**Selection rule (fixed before looking at results):** choose `k` by the **highest silhouette score**; the elbow is reported as supporting evidence and the final choice is explained in the notebook/README. The deployed feature set is the one whose chosen model has the higher silhouette; a tie favours the simpler 2-feature model.

### 3.4 Cluster interpretation
Clusters are profiled by their real mean `Age / Income / Score`, customer count and percentage. Each cluster mean is converted to **High / Medium / Low** relative to the whole sample (z-score threshold 0.5), combined with an age band, and mapped to an archetype (e.g. *Premium Enthusiasts*, *Affluent Savers*, *Budget Enthusiasts*, *Frugal & Dormant*, *Typical Mainstream*). Every segment receives:

- a descriptive name;
- a data-derived description (actual averages + size);
- **one concrete marketing action** grounded in those averages.

### 3.5 Reproducibility
- `random_state=42` and `n_init=10` everywhere.
- All artefacts are deterministic for the same input file.
- The same `build_segmentation` engine powers both `src/train.py` and the Streamlit upload flow, so the dashboard and the trained model behave identically.

---

## 4. Project structure

```
Customer Segmentation/
├── data/
│   ├── README.md                 # where Mall_Customers.csv goes + schema
│   └── Mall_Customers.csv        # ← supply the real dataset here (not invented)
├── notebooks/
│   └── customer_segmentation.ipynb   # self-contained, Google-Colab compatible
├── src/
│   ├── __init__.py
│   ├── config.py                 # paths, feature sets, random_state, k range
│   ├── preprocess.py             # load / validate / clean / scale
│   ├── segments.py               # segment naming, descriptions, actions
│   ├── plots.py                  # EDA, elbow/silhouette, PCA cluster, profile plots
│   ├── train.py                  # compare k & feature sets, fit, save artefacts
│   └── predict.py                # load bundle + predict one customer (with CLI)
├── tests/
│   ├── conftest.py               # small synthetic fixtures (tests only)
│   ├── test_preprocess.py        # validation, cleaning, scaling, errors
│   ├── test_predict.py           # prediction validation + bundle round-trip
│   └── test_train_pipeline.py    # k selection, artefacts, primary selection
├── outputs/                      # generated plots, CSVs and joblib models
│   └── .gitkeep
├── app.py                        # Streamlit dashboard
├── requirements.txt
├── pytest.ini
├── .gitignore
└── README.md
```

---

## 5. How to run

### 5.1 One-time setup (Windows PowerShell)

```powershell
cd "C:\Github\Customer Segmentation"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS / Linux:

```bash
cd "Customer Segmentation"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 5.2 Add the dataset

Copy the real file to:

```
data\Mall_Customers.csv
```

(The exact filename is recommended; the loader also recognises the standard Kaggle column names.)

### 5.3 Train and generate all outputs

```powershell
.\.venv\Scripts\python.exe -m src.train
```

This writes to `outputs/`:

- `eda_distributions.png`, `eda_relationships.png`
- `elbow_silhouette_income_score.png`, `clusters_income_score.png`, `segment_profile_bars_income_score.png`
- `elbow_silhouette_age_income_score.png`, `clusters_age_income_score.png`, `segment_profile_bars_age_income_score.png`
- `metrics_income_score.csv`, `metrics_age_income_score.csv`
- `segmented_customers_income_score.csv`, `segmented_customers_age_income_score.csv`
- `segment_profiles_income_score.csv`, `segment_profiles_age_income_score.csv`
- `segmented_customers.csv`, `segment_profiles.csv` (primary model)
- `kmeans_income_score.joblib`, `scaler_income_score.joblib`, `bundle_income_score.joblib`
- `kmeans_age_income_score.joblib`, `scaler_age_income_score.joblib`, `bundle_age_income_score.joblib`
- `kmeans_model.joblib`, `scaler.joblib`, `model_bundle.joblib` (primary)
- `model_selection.json` (chosen k, elbow, silhouette and selection rationale)

### 5.4 Predict a single customer (CLI)

For the primary **Income + Score** model:

```powershell
.\.venv\Scripts\python.exe -m src.predict --income 85 --score 80
```

If the primary model uses all three features, include age:

```powershell
.\.venv\Scripts\python.exe -m src.predict --age 28 --income 85 --score 80
```

A specific saved bundle can be selected with `--bundle outputs\bundle_income_score.joblib`.

### 5.5 Start the dashboard

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Then open the URL Streamlit prints (usually <http://localhost:8501>).

**Dashboard features**
- **Overview & Trained Model:** primary k/silhouette/elbow, segment profile table and expandable descriptions + actions, cluster/elbow/EDA plots, feature-set comparison, source data and downloads.
- **Upload & Segment:** upload any compatible CSV; empty files and wrong columns show clear errors; choose the feature set and automatic/manual k; view data quality, the elbow/silhouette chart, the cluster plot (PCA for 3 features), profiles, and download the labelled CSV and profile CSV.
- **Predict Customer:** pick the trained model or the current upload model, enter Age/Income/Score with range validation, and receive the segment, description and marketing action.

### 5.6 Run the tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

### 5.7 Google Colab notebook

Open `notebooks/customer_segmentation.ipynb` in Colab (upload it via [colab.research.google.com](https://colab.research.google.com/) → **File → Upload notebook**), run all cells, and upload `Mall_Customers.csv` when prompted. The notebook is self-contained (it does not import `src/`) and performs the same cleaning, EDA, k comparison, both feature sets, PCA plotting, profiling, prediction and CSV download.

### 5.8 Deploy it online

> **Do not deploy this Streamlit app to Vercel Functions.** Vercel's Python builder scans `app.py` for a top-level `app` / `application` / `handler` WSGI/ASGI object and fails with `PYTHON_ENTRYPOINT_NOT_FOUND`, because Streamlit is a persistent WebSocket server started with `streamlit run`, not a request/response serverless function. Adding a dummy `app` variable would make the build pass but the site still would not work. This repo includes `vercel.json` with `git.deploymentEnabled: false` to stop the failing Vercel auto-builds (you can also simply delete that Vercel project).

**Option A — Streamlit Community Cloud (recommended; free; builds straight from this GitHub repo):**

1. Go to <https://share.streamlit.io>, sign in with GitHub, then **Create app** → **Yup, I have an app**.
2. Repository: `ashish-kr09/Customer-Segmentation-`; branch: `main`; main file path: `app.py`.
3. Open **Advanced settings**, choose Python **3.12**, then **Deploy**. Every later `git push` to `main` redeploys automatically.

**Option B — Render:** `render.yaml` (Blueprint) and a `Procfile` are included. In Render choose **New → Blueprint** and select this repository; it installs `requirements.txt`, starts Streamlit on `$PORT`, and uses `/_stcore/health` as the health check.

**Option C — Docker / any container host (Render, Railway, Fly.io, Cloud Run, Hugging Face Docker Spaces):**

```bash
docker build -t customer-segmentation .
docker run -p 7860:7860 -e PORT=7860 customer-segmentation
```

Then open <http://localhost:7860>. The container runs `streamlit run app.py` and honours the host's `PORT` (default `7860`, the Hugging Face Spaces port).

The repository already includes the real `data/Mall_Customers.csv` and the trained `outputs/` artefacts, so the **Overview & Trained Model** tab shows the five real segments, plots and downloads immediately after deployment. The **Upload & Segment** tab additionally lets visitors cluster and download results for their own CSV.

---

## 6. Results

**Trained on the real dataset.** The committed `data/Mall_Customers.csv` is the genuine 200-customer Mall Customers file — the public Machine Learning A-Z mirror of the Kaggle dataset (this copy names the gender column `Genre`; the loader maps it to `Gender`). File SHA-256: `293887b3a8de822afa42629d01c2679006adcc8269890b19eba1ff8ab4a49075`.

**Data-quality report (actual `python -m src.preprocess` run):** 200 rows × 5 raw columns → **200 clean rows**; 0 duplicate rows, 0 missing values, 0 non-numeric values and 0 out-of-range values.

| Feature | Mean | Std | Min | Median | Max |
|---|---:|---:|---:|---:|---:|
| Age | 38.85 | 13.97 | 18 | 36.0 | 70 |
| Annual Income (k$) | 60.56 | 26.26 | 15 | 61.5 | 137 |
| Spending Score (1-100) | 50.20 | 25.82 | 1 | 50.0 | 99 |

### 6.1 EDA

![Age, income and score distributions](outputs/eda_distributions.png)

![Relationships between attributes](outputs/eda_relationships.png)

### 6.2 Feature set A — Income + Score

![Elbow and silhouette — income + score](outputs/elbow_silhouette_income_score.png)

![Clusters — income + score](outputs/clusters_income_score.png)

![Segment profile averages — income + score](outputs/segment_profile_bars_income_score.png)

### 6.3 Feature set B — Age + Income + Score (PCA projection)

![Elbow and silhouette — age + income + score](outputs/elbow_silhouette_age_income_score.png)

![Clusters — age + income + score (PCA)](outputs/clusters_age_income_score.png)

![Segment profile averages — age + income + score](outputs/segment_profile_bars_age_income_score.png)

### 6.4 Segment table and marketing actions

**Primary model: Income + Score, k = 5** (the deployed `model_bundle.joblib`).

| Cluster | Segment | Customers | Share | Avg Age | Avg Income (k$) | Avg Score |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Mid-life Typical Mainstream | 81 | 40.5% | 42.7 | 55.3 | 49.5 |
| 1 | Mid-life Premium Enthusiasts | 39 | 19.5% | 32.7 | 86.5 | 82.1 |
| 2 | Young Budget Enthusiasts | 22 | 11.0% | 25.3 | 25.7 | 79.4 |
| 3 | Mid-life Affluent Savers | 35 | 17.5% | 41.1 | 88.2 | 17.1 |
| 4 | Mid-life Frugal & Dormant | 23 | 11.5% | 45.2 | 26.3 | 20.9 |

**Segments and one marketing action each (derived from the actual averages):**

1. **Cluster 0 — Mid-life Typical Mainstream (81 customers, 40.5%):** average age 42.7, income $55.3k/yr, score 49.5/100 — the large middle. *Action:* run seasonal promotions plus personalised recommendations and A/B-test categories to discover affinity and increase purchase frequency.
2. **Cluster 1 — Mid-life Premium Enthusiasts (39, 19.5%):** average age 32.7, income $86.5k, score 82.1 — high income and high spending. *Action:* launch a VIP loyalty tier for this high-income (~$87k/yr), high-spending group: exclusive previews, premium bundles and referral rewards to protect and grow their spend.
3. **Cluster 2 — Young Budget Enthusiasts (22, 11.0%):** average age 25.3, income $25.7k, score 79.4 — low income but a very high spending score. *Action:* keep this budget-conscious but enthusiastic group (score ~79) engaged with value bundles, flash sales, gamified coupons and reward points.
4. **Cluster 3 — Mid-life Affluent Savers (35, 17.5%):** average age 41.1, income $88.2k, score 17.1 — high income but low spending. *Action:* re-engage this high-income (~$88k/yr) but cautious-spending group with quality-focused, personalised offers and private previews instead of broad discounts.
5. **Cluster 4 — Mid-life Frugal & Dormant (23, 11.5%):** average age 45.2, income $26.3k, score 20.9 — low income and low spending. *Action:* focus on clearance, essential-value packs and deep discounts through low-cost channels; send win-back coupons to dormant customers.

**Feature set B (Age + Income + Score), k = 6:** adding age splits the broad middle-income group into a Young and a Mature mainstream segment while preserving the four distinctive groups above.

| Cluster | Segment | Customers | Share | Avg Age | Avg Income (k$) | Avg Score |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Mature Typical Mainstream | 45 | 22.5% | 56.3 | 54.3 | 49.1 |
| 1 | Young Typical Mainstream | 39 | 19.5% | 26.8 | 57.1 | 48.1 |
| 2 | Mid-life Affluent Savers | 33 | 16.5% | 41.9 | 88.9 | 17.0 |
| 3 | Mid-life Premium Enthusiasts | 39 | 19.5% | 32.7 | 86.5 | 82.1 |
| 4 | Young Budget Enthusiasts | 23 | 11.5% | 25.0 | 25.3 | 77.6 |
| 5 | Mid-life Frugal & Dormant | 21 | 10.5% | 45.5 | 26.3 | 19.4 |

The authoritative per-customer labels are in `outputs/segmented_customers.csv`; full descriptions and actions are in `outputs/segment_profiles.csv` (and the `_age_income_score` variants).

### 6.5 Model selection

**Income + Score (deployed):** the silhouette peaks at **k = 5 (0.5547)** and the geometric elbow is also at **k = 5** — the two methods agree.

| k | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Inertia | 269.69 | 157.70 | 108.92 | **65.57** | 55.06 | 44.86 | 37.23 | 32.39 | 29.98 |
| Silhouette | 0.3213 | 0.4666 | 0.4939 | **0.5547** | 0.5399 | 0.5281 | 0.4552 | 0.4571 | 0.4432 |

**Age + Income + Score:** the best silhouette is **k = 6 (0.4284)** while the geometric elbow is at **k = 4**; the silhouette curve is nearly flat from k = 5 to 9, so the extra age dimension yields a weaker, less sharp structure.

| k | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Inertia | 389.39 | 295.21 | 205.23 | 168.25 | **133.87** | 117.01 | 103.87 | 93.09 | 82.39 |
| Silhouette | 0.3355 | 0.3578 | 0.4040 | 0.4166 | **0.4284** | 0.4172 | 0.4082 | 0.4177 | 0.4066 |

**Decision:** the 2-feature model is deployed because its chosen clustering is both stronger (silhouette **0.5547** vs **0.4284**) and simpler, and its elbow and silhouette agree on k = 5. `outputs/model_selection.json` records the chosen k, elbow k, scores, artefact paths, the selection rule, `random_state=42` and `n_init=10`.

**Prediction sanity check (actual CLI run against the saved model):**

- `python -m src.predict --income 85 --score 80` → **Cluster 1 — Mid-life Premium Enthusiasts**.
- `python -m src.predict --income 25 --score 20` → **Cluster 4 — Mid-life Frugal & Dormant**.

---

## 7. Testing strategy

- **Preprocessing tests:** column-name mapping (including `Genre`), duplicate/missing/invalid-value counts, missing-column and empty/header-only errors, byte parsing, `StandardScaler` zero mean/unit variance, range-violation reporting.
- **Prediction tests:** required-feature and range validation, non-numeric input, cluster range, separation of distinct customers, extra-age tolerance for the 2-feature model, joblib bundle round-trip, missing-model error.
- **Training integration tests:** k=2…10 metrics, elbow validity, manual k, all artefacts written, both feature sets + primary selection + `model_selection.json`.
- **Dashboard verification:** the app was additionally run headlessly with `streamlit.testing.v1.AppTest` for first render, valid upload → segmentation → prediction (2D and 3D/PCA), and wrong-column/empty/header-only uploads.

Test fixtures are small in-memory frames used **only** to verify code; they are never placed in `data/` or reported as project results.

---

## 8. Limitations and future work

1. **No purchase history:** Spending Score is the sole proxy for purchasing behaviour; it is not transaction data. Add recency/frequency/monetary (RFM) features if real orders become available.
2. **Small sample (200 customers):** segment sizes and actions should be validated with experiments before large campaigns.
3. **K-Means assumptions:** clusters are assumed convex and similarly scaled; K-Means can be sensitive to outliers and initialisation (mitigated here with fixed seeds and `n_init=10`). Consider Gaussian mixtures or DBSCAN for irregular shapes.
4. **Feature scope:** Gender is not used; categorical encoding or interaction features could be explored.
5. **k selection:** silhouette and the geometric elbow are heuristics; the final k should also be judged on segment size and business interpretability (the dashboard exposes both automatic and manual k).
6. **Drift:** retrain periodically as spending patterns change; the saved scaler must always be applied with its matching model.

---

## 9. Tech stack

Python 3.10+ · pandas · NumPy · scikit-learn (`KMeans`, `StandardScaler`, `PCA`, `silhouette_score`) · Matplotlib · Streamlit · pytest · joblib · Jupyter/Colab.
