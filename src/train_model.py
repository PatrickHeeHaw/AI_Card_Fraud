"""
Trains and compares a Random Forest and an XGBoost classifier on the
transaction data, handles class imbalance, and saves the better model
(by PR-AUC, the right metric for a ~9% minority class) to models/.
"""

import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)
from xgboost import XGBClassifier

FEATURES = [
    "distance_from_home",
    "distance_from_last_transaction",
    "ratio_to_median_purchase_price",
    "repeat_retailer",
    "used_chip",
    "used_pin_number",
    "online_order",
]
TARGET = "fraud"


def load_data(path="data/transactions.csv"):
    df = pd.read_csv(path)
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")
    return df


def evaluate(name, model, X_test, y_test, scaled=False, scaler=None):
    X_eval = scaler.transform(X_test) if scaled else X_test
    proba = model.predict_proba(X_eval)[:, 1]
    preds = (proba >= 0.5).astype(int)

    roc_auc = roc_auc_score(y_test, proba)
    pr_auc = average_precision_score(y_test, proba)
    cm = confusion_matrix(y_test, preds)

    print(f"\n{'=' * 50}\n{name}\n{'=' * 50}")
    print(f"ROC-AUC: {roc_auc:.4f}   PR-AUC: {pr_auc:.4f}")
    print("Confusion matrix [ [TN FP] [FN TP] ]:")
    print(cm)
    print(classification_report(y_test, preds, target_names=["legit", "fraud"]))

    return {"roc_auc": roc_auc, "pr_auc": pr_auc}


def main():
    df = load_data()
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # --- Random Forest (scale-invariant, but we scale for consistency w/ future models) ---
    scaler = StandardScaler().fit(X_train)
    X_train_scaled = scaler.transform(X_train)

    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train_scaled, y_train)
    rf_metrics = evaluate("Random Forest", rf, X_test, y_test, scaled=True, scaler=scaler)

    # --- XGBoost ---
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        random_state=42,
        n_jobs=-1,
    )
    xgb.fit(X_train, y_train)
    xgb_metrics = evaluate("XGBoost", xgb, X_test, y_test, scaled=False)

    # --- Pick the winner by PR-AUC (right metric for imbalanced fraud data) ---
    winner_name = "xgboost" if xgb_metrics["pr_auc"] >= rf_metrics["pr_auc"] else "random_forest"
    print(f"\nBest model by PR-AUC: {winner_name}")

    # Save BOTH models + scaler so the Streamlit app can offer either one
    joblib.dump(rf, "models/random_forest.joblib")
    joblib.dump(xgb, "models/xgboost.joblib")
    joblib.dump(scaler, "models/scaler.joblib")

    metadata = {
        "features": FEATURES,
        "target": TARGET,
        "metrics": {"random_forest": rf_metrics, "xgboost": xgb_metrics},
        "best_model": winner_name,
    }
    with open("models/metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("\nSaved models/random_forest.joblib, models/xgboost.joblib, "
          "models/scaler.joblib, models/metadata.json")


if __name__ == "__main__":
    main()
