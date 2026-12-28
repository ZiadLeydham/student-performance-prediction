# Student Performance Prediction

Data validation, `scikit-learn` modeling pipelines, and reproducible evaluation for predicting secondary-school final grades (`G3`) and identifying students at risk of failing (`G3 < 10`).

---

## 1. Overview

This project builds an end-to-end analytical and predictive pipeline on historical records from **649 students** across two Portuguese secondary schools (**33 original columns**), sourced from the **UCI Machine Learning Repository — Student Performance dataset** (Cortez & Silva, 2008).

It addresses two prediction tasks under two realistic timing constraints:

| Task | Target | Meaning | Selection Metric (5-Fold CV) |
|---|---|---|---|
| **Regression** | `G3` | Final grade on a `0–20` scale | Lowest mean CV MAE |
| **Classification** | `pass_fail` | `1` = pass (`G3 >= 10`), `0` = fail (`G3 < 10`) | Highest mean CV Fail F1 |

Because the dataset is imbalanced (**549 passing / 84.6%** vs. **100 failing / 15.4%**), classification models are selected using **failing-class F1** rather than raw accuracy.

---

## 2. Data Quality & Leakage Prevention

Before modeling, the dataset goes through explicit quality checks and leakage safeguards designed for reproducible tabular pipelines:

| Check / Safeguard | Result / Implementation |
|---|---|
| **Missing values** | `0` missing entries across all 33 columns; no imputation needed |
| **Duplicate rows** | `0` duplicate rows detected |
| **Numeric validation** | Range and integer-value checks on grades, age, and ordinal scales (`0` invalid) |
| **Categorical validation** | Allowlist membership and leading/trailing whitespace checks (`0` invalid) |
| **Outlier inspection** | Flagged via `1.5 × IQR` fences; inspected rather than blindly dropped |
| **Zero grades (`G3 = 0`)** | `15` records retained because `0` is a valid grade with unconfirmed dropout status |
| **Temporal leakage** | Total `absences` excluded; prior grades separated into two timing scenarios |
| **Train/test split** | Stratified `80/20` split (`519` train / `130` test, `random_state = 42`) |
| **Pipeline isolation** | `ColumnTransformer` fitted strictly inside each 5-fold CV split |

Preprocessing uses `StandardScaler` for numeric features and `OneHotEncoder(handle_unknown='ignore')` for categorical features inside a `scikit-learn` `Pipeline`. Cross-validation uses `KFold` (5 splits) for regression and `StratifiedKFold` (5 splits) for classification on the training set only; the held-out test set is reserved solely for final reporting.

---

## 3. Feature Scenarios

Two engineered features were added without touching `G3`:
- `parent_education = (Medu + Fedu) / 2`
- `grade_change = G2 - G1`

The same input groups are evaluated for both regression and classification:

| Scenario | Feature Count | Included Features |
|---|---|---|
| **Early Warning** | `12` | `failures`, `studytime`, `traveltime`, `parent_education`, `school`, `higher`, `reason`, `schoolsup`, `famsup`, `paid`, `internet`, `activities` |
| **After G2** | `14` | All 12 Early Warning features + `G2` and `grade_change` |

---

## 4. Key Results

All models are ranked strictly by **5-fold training cross-validation**, with held-out test metrics (`n = 130`) reported for context.

### Regression (`G3`, 0–20 scale)

7 pipelines were compared per scenario: Mean baseline, Linear Regression, Decision Tree, Random Forest, KNN, Gradient Boosting, and a Vanilla ANN (`MLPRegressor`, layers `32 → 16` with ReLU and standardized target).

| Scenario | Selected Model | CV MAE (SD) | Test MAE | Test RMSE | Test R² | Within 1 pt |
|---|---|---|---|---|---|---|
| **After G2** | Gradient Boosting | `0.823` (`0.102`) | `0.764` | `1.278` | `0.868` | `80.8%` |
| **After G2** | *Mean baseline* | `2.375` (`0.129`) | `2.551` | `3.526` | `-0.001` | `26.9%` |
| **Early Warning** | Gradient Boosting | `1.945` (`0.150`) | `2.246` | `3.148` | `0.202` | `30.0%` |
| **Early Warning** | *Mean baseline* | `2.375` (`0.129`) | `2.551` | `3.526` | `-0.001` | `26.9%` |

*(Note: After G2, Linear Regression was very close on CV MAE at `0.825` with a slightly higher Test R² of `0.880`.)*

### Classification (`pass_fail`, failing class = `0`)

8 pipelines were compared per scenario: Majority baseline, Logistic Regression, Decision Tree, Random Forest, KNN, SVM (RBF), Gradient Boosting, and a Vanilla ANN (`MLPClassifier`, layers `32 → 16` with ReLU, unweighted). Logistic Regression, Decision Tree, Random Forest, and SVM used `class_weight='balanced'`.

| Scenario | Selected Model | CV Fail F1 (SD) | Test Acc | Bal. Acc | Fail Prec | Fail Recall | Fail F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| **After G2** | Gradient Boosting | `0.748` (`0.080`) | `90.8%` | `82.3%` | `70.0%` | `70.0%` (14/20) | `0.700` | `0.964` |
| **After G2** | *Majority baseline* | `0.000` (`0.000`) | `84.6%` | `50.0%` | `0.0%` | `0.0%` (0/20) | `0.000` | `0.500` |
| **Early Warning** | Random Forest | `0.548` (`0.026`) | `66.9%` | `60.0%` | `23.3%` | `50.0%` (10/20) | `0.317` | `0.706` |
| **Early Warning** | *Majority baseline* | `0.000` (`0.000`) | `84.6%` | `50.0%` | `0.0%` | `0.0%` (0/20) | `0.000` | `0.500` |

**Main takeaway:** Prior academic grades drive most of the predictive signal. On this small dataset, simpler tree-based and linear models outperformed the Vanilla ANN on the primary CV selection metrics.

---

## 5. Hybrid Structured-Query & Local RAG Assistant (`rag/`)

To let reviewers query both **raw tabular metrics** and **project documentation** without cloud API keys or LLM arithmetic hallucinations, `rag/` implements a two-path local query engine powered by **Ollama** and **ChromaDB**:

| Path | Trigger | How It Works | Output Guarantee |
|---|---|---|---|
| **Deterministic Pandas Path (`numbers`)** | Aggregation questions (`mean`, `median`, `min`, `max`, `count`, `pass_rate`) | Schema-constrained JSON router (`FORM`) maps filters & `group_by` directly to pandas on `data/Student_performance_cleaned.csv` | Exact computed statistics; raises explicit validation errors on invalid filter values |
| **Grounded RAG Path (`text`)** | Methodology, interpretation, column definitions, and limitations | SHA-256 content-fingerprinted persistent ChromaDB store (`nomic-embed-text:v1.5`) answered by `qwen2.5:latest` (`temperature = 0`) | Grounded strictly in retrieved passages with anti-causation rules and refusal on missing facts |

- **Indexed sources (single source of truth):** `notebooks/student_performance_prediction.ipynb` (markdown headings + printed outputs), `docs/Student_Performance_Prediction_Project_Report.pdf` (page-by-page text via `pypdf`), and `data/column_descriptions.json` (33 UCI feature definitions). Optional `.pptx` files dropped into `docs/` are indexed automatically if `python-pptx` is installed.
- **Rebuilding & caching:** A SHA-256 fingerprint over the embedding model name and chunk contents ensures the local ChromaDB collection (`rag/chroma_db/`, gitignored) is only rebuilt when project files change.
- **Local web interface:** `rag/app.py` serves a lightweight stdlib HTTP app bound strictly to `127.0.0.1:8765`, and `rag/page.html` renders all model outputs via `textContent` to avoid HTML/script injection.

---

## 6. Repository Structure

| Path | Description |
|---|---|
| `notebooks/student_performance_prediction.ipynb` | Executed notebook: validation, EDA, pipelines, evaluation, and plots |
| `data/Student_performance_cleaned.csv` | Public UCI Student Performance dataset (`649 × 33`) |
| `data/column_descriptions.json` | Official UCI feature dictionary for all 33 columns |
| `docs/Student_Performance_Prediction_Project_Report.pdf` | 8-page summary report of the methodology and results |
| `rag/rag.py` | Hybrid pandas query router + fingerprinted ChromaDB RAG engine |
| `rag/app.py` | Local stdlib HTTP server (`127.0.0.1:8765`) for the query interface |
| `rag/page.html` | Lightweight browser UI with `textContent`-safe rendering |
| `rag/start.bat` | Windows launcher that detects a local `.venv` or system Python |
| `rag/requirements.txt` | Optional dependencies for the local RAG interface |
| `requirements.txt` | Python dependencies required to run the notebook |
| `.gitignore` | Excludes caches, checkpoints, `.env`, `*.pkl`, and `chroma_db/` |
| `README.md` | Project documentation and key findings |

*Note: `docs/Student_Performance_Prediction_Project_Report.pdf` documents the full university course deliverable, including a local Streamlit prototype that is omitted from this repository to keep the repo focused on the reproducible data pipeline, analysis, and local query engine.*

---

## 7. How to Run Locally

### Modeling Notebook

```bash
git clone https://github.com/ZiadLeydham/student-performance-prediction.git
cd student-performance-prediction
pip install -r requirements.txt
jupyter notebook notebooks/student_performance_prediction.ipynb
```

The notebook loads the dataset using the relative path `../data/Student_performance_cleaned.csv`, so it runs directly from the `notebooks/` directory without path edits.

### Optional Local Hybrid Query & RAG App

Requires [Ollama](https://ollama.com/) installed locally (no API keys required):

```bash
ollama pull nomic-embed-text:v1.5
ollama pull qwen2.5:latest
pip install -r rag/requirements.txt
python rag/app.py
```

On Windows, you can also double-click `rag/start.bat` after installing dependencies. The server binds to `http://127.0.0.1:8765` and builds `rag/chroma_db/` automatically on first run.

---

## 8. Limitations

- **Small, narrow sample:** All 649 records come from two Portuguese secondary schools; generalization to other schools, curricula, or years requires external validation.

---

## 9. Dataset Reference

P. Cortez and A. Silva (2008). *Using Data Mining to Predict Secondary School Student Performance.* In A. Brito and J. Teixeira (Eds.), Proceedings of 5th FUBUTEC, pp. 5–12. UCI Machine Learning Repository: [Student Performance Dataset](https://archive.ics.uci.edu/dataset/320/student+performance).
