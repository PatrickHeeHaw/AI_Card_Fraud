# Real-Time Credit Card Fraud Detection

An end-to-end pipeline: synthetic (Kaggle-schema) data → trained Random Forest
& XGBoost models → interactive Streamlit UI that scores a transaction as
legit/fraud in real time.

## Project structure

```
fraud_pipeline/
├── app.py                       # Streamlit UI
├── requirements.txt
├── data/
│   └── transactions.csv         # generated dataset
├── models/                      # trained models (created by train_model.py)
│   ├── random_forest.joblib
│   ├── xgboost.joblib
│   ├── scaler.joblib
│   └── metadata.json
└── src/
    ├── generate_data.py         # synthetic data generator
    ├── load_real_kaggle_data.py # optional: pull the real Kaggle dataset instead
    └── train_model.py           # trains + compares RF and XGBoost
```

## Quickstart

```bash
pip install -r requirements.txt

# 1. Generate the dataset (or use the real one, see below)
python src/generate_data.py

# 2. Train and compare Random Forest vs XGBoost
python src/train_model.py

# 3. Launch the UI
streamlit run app.py
```

Open the URL Streamlit prints (usually http://localhost:8501).

## About the dataset

This ships with a **synthetic dataset** generated to match the exact schema
of a real, public Kaggle dataset: [`dhanushnarayananr/credit-card-fraud`](https://www.kaggle.com/datasets/dhanushnarayananr/credit-card-fraud).
That dataset was chosen over the more famous `mlg-ulb/creditcardfraud` because
its features are human-interpretable (distance from home, price ratio, chip
usage, etc.) rather than anonymized PCA components (`V1`...`V28`) — so a user
can actually fill out a meaningful form in the UI.

**To use the real Kaggle data:**

```bash
pip install kaggle
# put your Kaggle API token at ~/.kaggle/kaggle.json (from kaggle.com/settings)
python src/load_real_kaggle_data.py
python src/train_model.py
streamlit run app.py
```

No other code changes needed — the real dataset has identical columns.

## Model approach

- **Class imbalance**: handled via `class_weight="balanced"` (Random Forest)
  and `scale_pos_weight` (XGBoost) rather than naive resampling, to avoid
  overfitting to duplicated minority samples.
- **Evaluation metric**: PR-AUC (precision-recall AUC) is used to pick the
  winning model, since ROC-AUC is optimistic on imbalanced data — with ~9%
  fraud, a model can get a high ROC-AUC while still missing a lot of fraud.
- **Both models are saved**, and the Streamlit sidebar lets you switch
  between them live and see their held-out test metrics.

## Deploying it for real

This repo runs as-is on:
- **Streamlit Community Cloud** — push to GitHub, connect the repo, point it
  at `app.py`. Free and the fastest path to a public URL.
- **Docker / any cloud VM** — `pip install -r requirements.txt && streamlit
  run app.py --server.port 80 --server.address 0.0.0.0`.
- **Hugging Face Spaces** (Streamlit SDK) — same idea, drop the repo in.

For a genuine real-time production system (as opposed to this demo), you'd
typically also want:
- A model-serving API (FastAPI/BentoML) behind the UI, so scoring can be
  called from your actual payment pipeline, not just a form.
- Feature computation from a real-time feature store (distance/ratio features
  need live customer history, not just what's typed into a form).
- Model monitoring for drift, since fraud patterns evolve — retrain on a
  schedule and track precision/recall in production, not just at training time.
