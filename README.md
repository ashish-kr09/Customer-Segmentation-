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

**What works on the hosted app before the dataset is committed:** the **Upload & Segment** tab is fully functional — a visitor uploads a CSV, gets clusters/plots/profiles, predicts a customer and downloads results. The **Overview & Trained Model** tab additionally needs the real `data/Mall_Customers.csv` and the generated `outputs/` artefacts committed (run `python -m src.train`, then commit `data/` and `outputs/`).

---

## 6. Results

> **Status — awaiting the real dataset.** The project is code-complete and the full pipeline, dashboard and notebook have been executed successfully on temporary, clearly-labelled synthetic fixtures used only for testing. Per the project rule, **no dataset was invented and no numeric findings are reported as real**. The real `Mall_Customers.csv` was not present in the folder, Downloads, Desktop, Documents, `C:\Github` or the `E:` drive when the project was built.
>
> After adding `data/Mall_Customers.csv` and running `python -m src.train`, the plots and tables below are generated from the real data and this section is updated with the actual metrics and segment table. The image links already point at the exact files the training run creates.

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

The authoritative table is written to `outputs/segment_profiles.csv` and `outputs/segmented_customers.csv`; the dashboard renders it with full descriptions. After the real training run, the actual table (means, counts, percentages and actions) is pasted here.

### 6.5 Model selection

`outputs/model_selection.json` records, for each feature set: chosen k, geometric elbow k, silhouette at the chosen k, best silhouette, artefact paths, the selection rule, `random_state=42` and `n_init=10`.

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
