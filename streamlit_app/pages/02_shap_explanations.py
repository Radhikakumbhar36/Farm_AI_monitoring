"""View SHAP explanations for predictions."""
import streamlit as st
import pandas as pd
import requests
from urllib.parse import urljoin
import os
import json

load_dotenv = __import__('dotenv').load_dotenv
load_dotenv()

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.title("Prediction Explanations (SHAP)")

st.write("View SHAP values and explanations for recent predictions.")

try:
    r = requests.get(urljoin(API_URL, "/api/cattle/predictions?limit=50"), timeout=10)
    r.raise_for_status()
    preds = r.json()
except Exception as e:
    st.error(f"Failed to fetch predictions: {e}")
    preds = []

if not preds:
    st.info("No predictions found.")
else:
    pred_df = pd.DataFrame(preds)
    
    # Select a prediction
    pred_idx = st.selectbox(
        "Select a prediction",
        options=range(len(preds)),
        format_func=lambda i: f"ID {preds[i]['id']} | Cattle {preds[i]['cattle_id']} | {preds[i]['prediction_date']}"
    )
    
    selected = preds[pred_idx]
    st.subheader(f"Prediction ID: {selected['id']}")
    
    col1, col2 = st.columns(2)
    with col1:
        st.write(f"**Cattle ID:** {selected['cattle_id']}")
        st.write(f"**Model:** {selected['model_name']}")
        st.write(f"**Horizon:** {selected['horizon_days']} days")
        st.write(f"**Date:** {selected['prediction_date']}")
    
    with col2:
        st.write(f"**Alerted:** {selected['alerted']}")
        pred_json = selected.get("prediction_json", {})
        if pred_json:
            st.write("**Prediction JSON:**")
            st.json(pred_json)
    
    shap_vals = selected.get("shap_values")
    if shap_vals:
        st.subheader("SHAP Values")
        st.write("Feature importance (SHAP):")
        st.json(shap_vals)
    else:
        st.info("No SHAP values available for this prediction.")
    
    explanation = selected.get("explanation_text")
    if explanation:
        st.subheader("Explanation")
        st.write(explanation)
    else:
        st.info("No explanation available.")

st.caption("Make sure the backend is running.")
