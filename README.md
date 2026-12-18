# Credit Card Fraud Detection

How many fraudulent transactions can a review team catch, and how many alerts must it investigate? This project trains and evaluates classifiers on 284,807 card transactions and exposes two decision thresholds through a scoring API.

[Results](#results) · [Quick start](#quick-start) · [How it works](#how-it-works)

It covers the whole lifecycle: data download with checksum, exploratory analysis, leakage-free resampling with **SMOTE**, five classifiers (**Logistic Regression, Random Forest, SVM**, Gradient Boosting and an RF + GB ensemble), cross-validated model selection, **threshold tuning for ≥ 94% recall**, cost-based evaluation, **SHAP** explanations for every decision, a **FastAPI** scoring service, a **Streamlit** dashboard, drift monitoring, Docker and CI.

## Results

Held-out test set: 56,962 transactions, 98 frauds, never used for training, model selection or threshold choice. Full report: [reports/model_comparison.md](reports/model_comparison.md).

**Served model: soft-voting ensemble of Random Forest + Gradient Boosting (both trained with SMOTE)**, selected on 5-fold out-of-fold PR-AUC.

| Operating point | Recall | Precision | Frauds caught | False alerts (of 56,864 legit) |
|---|---|---|---|---|
| **Alert / review queue**: recall ≥ 94% target | **94.9%** | 2.6% | 93 / 98 | 3,537 (6.2%) |
| **High risk**: best F1 | 80.6% | **96.3%** | 79 / 98 | 3 |
| Minimum business cost | 89.8% | 47.3% | 88 / 98 | 98 |

Test PR-AUC **0.879**, ROC-AUC **0.983**. Scoring latency through the API: **p50 8 ms, p95 20 ms** per transaction.

| Model | 5-fold CV PR-AUC | Test PR-AUC | Test ROC-AUC |
|---|---|---|---|
| **Ensemble (RF + GB)** | **0.854 ± 0.020** | 0.879 | 0.983 |
| Gradient Boosting + SMOTE | 0.852 ± 0.025 | 0.883 | 0.986 |
| Random Forest + SMOTE | 0.850 ± 0.020 | 0.875 | 0.983 |
| Logistic Regression (no resampling) | 0.763 ± 0.044 | 0.742 | 0.968 |
| Logistic Regression + SMOTE | 0.762 ± 0.047 | 0.744 | 0.969 |
| SVM (RBF) + SMOTE | 0.724 ± 0.063 | 0.724 | 0.976 |

What the numbers say:

- **Every model can reach ~94% recall, but precision there is only 1.4–2.6%.** About 10% of frauds look almost exactly like normal transactions in these features, and precision drops sharply past ~88% recall (see the PR curves). So the service uses **two tiers**: a recall-first review alert and a high-precision "high risk" flag, instead of a single threshold that does both badly.
- **SMOTE helps the tree models, not the linear one.** In cross-validation on the development set, Gradient Boosting with SMOTE scored 0.850 PR-AUC vs 0.826 without resampling and 0.734 with `class_weight="balanced"`. Logistic regression scored the same with or without SMOTE.
- **The ensemble ranks frauds better at high recall.** At 85% recall it had 74% out-of-fold precision, vs 63–64% for RF or GB alone, which is why it was selected even though GB alone has a slightly higher test PR-AUC. Selection never looked at the test set.
- **Money:** frauds here are small (mean 122). At a review cost of 5 per alert, the 94%-recall policy spends more on reviews than it saves (−7,640 on the test set), while the minimum-cost threshold saves **7,892 of the 10,645** fraud amount. The dashboard's threshold explorer shows this trade-off live.

| | |
|---|---|
| ![PR curves](reports/figures/pr_curves.png) | ![Confusion matrices](reports/figures/confusion_matrix.png) |
| ![SHAP](reports/figures/shap_beeswarm.png) | ![Cost vs threshold](reports/figures/cost_curve.png) |

## Project structure

```
credit-card-fraud-detection/
├── configs/config.yaml          every setting: split, SMOTE ratio, model params, recall target, costs
├── fraud_detection/
│   ├── data.py                  download + MD5 check, schema validation, stratified split
│   ├── features.py              FeatureBuilder: log(Amount), cyclical hour of day (sklearn transformer)
│   ├── models.py                imblearn pipelines (SMOTE inside), averaging ensemble
│   ├── evaluate.py              PR-AUC, threshold selection (recall target / F1 / min cost), business cost
│   ├── train.py                 out-of-fold CV, model selection, test report, artifacts
│   ├── explain.py               SHAP in probability space, works for RF, GB, LogReg and the ensemble
│   ├── predict.py               FraudModel: load bundle, score, risk tiers, explain
│   ├── api.py                   FastAPI service
│   ├── monitoring.py            Population Stability Index drift checks
│   └── plots.py                 report figures
├── dashboard/app.py             Streamlit dashboard
├── notebooks/01_eda.ipynb       exploratory data analysis (executed)
├── scripts/
│   ├── simulate_stream.py       replay transactions against the live API
│   ├── drift_check.py           day 1 vs day 2 drift report
│   └── build_notebook.py        regenerates the EDA notebook
├── models/                      fraud_model.joblib + model_card.json
├── reports/                     model_comparison.md, metrics.json, figures/, test predictions
├── data/sample/                 2,000 labelled demo transactions from the test split
├── tests/                       24 pytest tests on synthetic data (no download needed)
├── Dockerfile, docker-compose.yml
├── .github/workflows/ci.yml     lint + tests on 3.11/3.12, Docker build + API smoke test
└── main.py, Makefile
```

## Quick start

Requires Python 3.10+ (developed on 3.12, macOS M2 with 8 GB RAM).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
```

```bash
python main.py download     # 150 MB CSV, MD5-verified
```

```bash
python main.py train        # ~15 min: 5 models x 5 folds, then reports + model
```

```bash
pytest                      # 24 tests, ~15 s
```

`make` targets wrap the same steps: `make data train test api dashboard stream drift docker`.

The trained model, reports and demo data are already committed, so the API and dashboard run without retraining.

### Serve the API

```bash
python main.py serve        # http://127.0.0.1:8000/docs
```

```bash
curl -s localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "Time": 406, "V1": -2.3122, "V2": 1.952, "V3": -1.6099, "V4": 3.9979, "V5": -0.5222, "V6": -1.4265,
  "V7": -2.5374, "V8": 1.3917, "V9": -2.7701, "V10": -2.7723, "V11": 3.202, "V12": -2.8999, "V13": -0.5952,
  "V14": -4.2893, "V15": 0.3897, "V16": -1.1407, "V17": -2.8301, "V18": -0.0168, "V19": 0.417, "V20": 0.1269,
  "V21": 0.5172, "V22": -0.035, "V23": -0.4652, "V24": 0.3202, "V25": 0.0445, "V26": 0.1778, "V27": 0.2611,
  "V28": -0.1433, "Amount": 0 }'
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | liveness and whether a model is loaded |
| `GET /model` | model name, thresholds, policy, test metrics |
| `POST /predict` | one transaction → probability, `is_fraud`, `risk_level` (low / medium / high) |
| `POST /predict/batch` | up to 10,000 transactions |
| `POST /explain?top_k=8` | prediction plus the top SHAP feature contributions |
| `GET /stats` | transactions scored and flagged since start |

Every response carries an `X-Process-Time-Ms` header. Replay a live stream against it:

```bash
python scripts/simulate_stream.py --n 300
```

### Dashboard

```bash
streamlit run dashboard/app.py   # http://localhost:8501
```

Four tabs: model comparison (PR / ROC curves, SHAP), threshold explorer (move the threshold and see recall, precision, alert volume and money saved), single-transaction scoring with a SHAP explanation (editable amount and hour), and batch CSV scoring with download.

### Docker

```bash
docker compose up --build        # API on :8000, dashboard on :8501
```

### Score a CSV from the command line

```bash
python main.py predict data/sample/demo_transactions.csv -o scored.csv
```

## How it works

### Data

[Kaggle "Credit Card Fraud Detection"](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (ULB Machine Learning Group): two days of European card transactions from September 2013. `V1`–`V28` are PCA components (the original features are confidential), plus `Time` and `Amount`. The CSV is downloaded from the public TensorFlow mirror of the same file and checked against its MD5, so no Kaggle account is needed.

### Pipeline

```mermaid
flowchart LR
    A[creditcard.csv<br/>284,807 rows] --> B[Validate schema<br/>MD5 check]
    B --> C[Stratified split<br/>80% dev / 20% test]
    C --> D[5-fold CV on dev]
    subgraph "each training fold"
      D --> E[FeatureBuilder<br/>log amount, hour sin/cos]
      E --> F[SMOTE<br/>frauds to 10% of legit]
      F --> G[LogReg / RF / SVM / GB]
    end
    G --> H[Out-of-fold scores]
    H --> I[Select model by OOF PR-AUC<br/>+ pick thresholds]
    I --> J[Refit on all dev rows]
    J --> K[Score test set once]
    K --> L[model bundle + card<br/>reports + figures]
    L --> M[FastAPI]
    L --> N[Streamlit]
```

Design choices that matter:

- **No leakage from SMOTE.** Oversampling before splitting puts synthetic neighbours of test frauds into training and inflates every metric. Here SMOTE is a step inside an `imblearn` pipeline, so it only ever sees the training part of each fold, and never the test set.
- **Accuracy is not used.** Predicting "legit" for everything is 99.83% accurate. Models are compared on **PR-AUC** (average precision), and operating points on recall and precision.
- **Out-of-fold selection.** Five-fold out-of-fold predictions on the 80% development set give 394 frauds to choose models and thresholds on, instead of ~99 in a single validation split. That matters when the target is "miss at most 6% of frauds". The 20% test set is scored once, at the end.
- **The threshold is chosen, not 0.5.** After SMOTE, probabilities are no longer calibrated to the 0.17% base rate. Thresholds are picked on out-of-fold scores:
  - **alert** (review queue): the highest threshold that keeps recall ≥ 94%, i.e. the best precision that still meets the recall target;
  - **high risk** (block or call the customer): the threshold with the best F1.
- **Features.** `log1p(Amount)` for the heavy-tailed amounts, and `Time` turned into a cyclical hour of day (fraud rate peaks at night). Raw `Time` is dropped: "seconds since the start of the capture" does not exist for new transactions.
- **SVM at scale.** An RBF SVM is O(n²), so it trains on all frauds plus 20,000 randomly sampled legitimate rows, then SMOTE.
- **Explanations.** SHAP values are converted to probability space so that, for every model including the ensemble, base value + contributions = the predicted probability (checked in the tests).

### Monitoring

`fraud_detection/monitoring.py` computes the Population Stability Index (PSI) per feature. `scripts/drift_check.py` uses it to compare day 1 with day 2 of the data:

```bash
python scripts/drift_check.py
```

Even one day apart, 8 of 29 features shift significantly (PSI > 0.25; V1 1.57, V3 1.43, V28 1.05). That is why a production version would track PSI and the alert rate (`GET /stats`) and retrain on fresh data.

## Limitations

- Two days of data from 2013; fraud patterns drift, so a production model would need regular retraining and monitoring of alert rates.
- `V1`–`V28` are anonymous PCA components: there is no way to add domain features (merchant, device, customer history), which is where most real-world gains come from.
- The cost model (missed fraud = its amount, each alert = a fixed review cost) is a simplification; set `cost.review_cost` in the config to your own number.
- The dataset has ~1,000 duplicated rows; they are kept, as identical repeated transactions are plausible.

## Tech stack

Python, pandas, NumPy, scikit-learn, imbalanced-learn (SMOTE), SHAP, Matplotlib, Plotly, FastAPI, Pydantic, Uvicorn, Streamlit, pytest, Ruff, Docker, GitHub Actions.
