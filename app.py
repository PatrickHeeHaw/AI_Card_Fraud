import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(page_title="Fraud Detection Demo", page_icon="💳", layout="centered")

FEATURES = [
    "distance_from_home",
    "distance_from_last_transaction",
    "ratio_to_median_purchase_price",
    "repeat_retailer",
    "used_chip",
    "used_pin_number",
    "online_order",
]


@st.cache_resource
def load_artifacts():
    rf = joblib.load("models/random_forest.joblib")
    xgb = joblib.load("models/xgboost.joblib")
    scaler = joblib.load("models/scaler.joblib")
    with open("models/metadata.json") as f:
        metadata = json.load(f)
    return rf, xgb, scaler, metadata


def predict(model_name, row_df, rf, xgb, scaler):
    if model_name == "Random Forest":
        X = scaler.transform(row_df)
        proba = rf.predict_proba(X)[0, 1]
    else:
        proba = xgb.predict_proba(row_df)[0, 1]
    return proba


def gauge(proba: float):
    color = "#d62728" if proba >= 0.5 else "#2ca02c"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=proba * 100,
        number={"suffix": "%"},
        title={"text": "Fraud probability"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": color},
            "steps": [
                {"range": [0, 50], "color": "#eafaf1"},
                {"range": [50, 100], "color": "#fdecea"},
            ],
            "threshold": {
                "line": {"color": "black", "width": 3},
                "thickness": 0.9,
                "value": 50,
            },
        },
    ))
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=10))
    return fig


def main():
    st.title("💳 Real-Time Fraud Detection")
    st.caption(
        "Enter transaction details to see whether the model flags it as fraudulent. "
        "Model trained on a synthetic dataset that mirrors a real Kaggle fraud-detection "
        "schema (distance / price-ratio / chip / pin / online-order features)."
    )

    try:
        rf, xgb, scaler, metadata = load_artifacts()
    except FileNotFoundError:
        st.error(
            "Model files not found. Run `python src/generate_data.py` then "
            "`python src/train_model.py` first to create the data and models."
        )
        st.stop()

    with st.sidebar:
        st.header("⚙️ Settings")
        model_choice = st.radio("Model", ["Random Forest", "XGBoost"], index=0)
        threshold = st.slider(
            "Fraud decision threshold", 0.05, 0.95, 0.50, 0.05,
            help="Probability above which a transaction is flagged as fraud."
        )
        st.divider()
        st.subheader("Model performance (test set)")
        m = metadata["metrics"]["random_forest" if model_choice == "Random Forest" else "xgboost"]
        st.metric("ROC-AUC", f"{m['roc_auc']:.3f}")
        st.metric("PR-AUC", f"{m['pr_auc']:.3f}")

    st.subheader("Transaction details")

    col1, col2 = st.columns(2)
    with col1:
        distance_from_home = st.number_input(
            "Distance from home (km)", min_value=0.0, max_value=1000.0, value=12.0, step=1.0
        )
        distance_from_last_transaction = st.number_input(
            "Distance from last transaction (km)", min_value=0.0, max_value=1000.0, value=5.0, step=1.0
        )
        ratio_to_median_purchase_price = st.number_input(
            "Ratio to median purchase price",
            min_value=0.0, max_value=50.0, value=1.2, step=0.1,
            help="e.g. 5.0 means this purchase is 5x the customer's typical purchase amount"
        )
        online_order = st.selectbox("Online order?", ["No", "Yes"], index=0)

    with col2:
        repeat_retailer = st.selectbox("Repeat retailer (bought here before)?", ["Yes", "No"], index=0)
        used_chip = st.selectbox("Chip used?", ["Yes", "No"], index=0)
        used_pin_number = st.selectbox("PIN used?", ["Yes", "No"], index=0)

    st.divider()

    with st.expander("🧪 Try preset scenarios"):
        c1, c2 = st.columns(2)
        if c1.button("Load a typical LEGIT transaction"):
            st.session_state.update({
                "distance_from_home": 8.0, "distance_from_last_transaction": 3.0,
                "ratio_to_median_purchase_price": 0.9,
            })
        if c2.button("Load a typical FRAUD pattern"):
            st.session_state.update({
                "distance_from_home": 210.0, "distance_from_last_transaction": 95.0,
                "ratio_to_median_purchase_price": 6.5,
            })

    row = pd.DataFrame([{
        "distance_from_home": distance_from_home,
        "distance_from_last_transaction": distance_from_last_transaction,
        "ratio_to_median_purchase_price": ratio_to_median_purchase_price,
        "repeat_retailer": 1 if repeat_retailer == "Yes" else 0,
        "used_chip": 1 if used_chip == "Yes" else 0,
        "used_pin_number": 1 if used_pin_number == "Yes" else 0,
        "online_order": 1 if online_order == "Yes" else 0,
    }])[FEATURES]

    if st.button("🔍 Check transaction", type="primary", use_container_width=True):
        proba = predict(model_choice, row, rf, xgb, scaler)
        is_fraud = proba >= threshold

        st.plotly_chart(gauge(proba), use_container_width=True)

        if is_fraud:
            st.error(f"🚨 **FLAGGED AS FRAUD** — probability {proba:.1%} (threshold {threshold:.0%})")
        else:
            st.success(f"✅ **Looks legitimate** — fraud probability {proba:.1%} (threshold {threshold:.0%})")

        with st.expander("See input features sent to the model"):
            st.dataframe(row, use_container_width=True)


if __name__ == "__main__":
    main()
