"""
Streamlit page: Real-time predictions dashboard
Shows latest predictions, risk scores, alerts, and model confidence.
"""
import streamlit as st
import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta
import json

# Page config
st.set_page_config(page_title="Predictions Dashboard", layout="wide")
st.title("🔮 Predictions Dashboard")

# API config
API_URL = "http://127.0.0.1:8000"

# Load predictions
@st.cache_data(ttl=300)
def load_predictions(limit=50):
    """Fetch latest predictions from API."""
    try:
        response = requests.get(f"{API_URL}/api/cattle/predictions?limit={limit}", timeout=10)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        st.error(f"Failed to load predictions: {e}")
        return []


# Display section
st.markdown("### 📊 Latest Predictions")

predictions = load_predictions()
if not predictions:
    st.warning("No predictions available yet. Run ingest and predict first.")
else:
    # Convert to DataFrame for easier display
    df_preds = pd.DataFrame(predictions)
    
    # Display key metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        n_high_risk = len(df_preds[df_preds.get("risk_score", 0) > 0.6])
        st.metric("🔴 High Risk", n_high_risk)
    
    with col2:
        n_medium_risk = len(df_preds[(df_preds.get("risk_score", 0) > 0.3) & (df_preds.get("risk_score", 0) <= 0.6)])
        st.metric("🟡 Medium Risk", n_medium_risk)
    
    with col3:
        n_low_risk = len(df_preds[df_preds.get("risk_score", 0) <= 0.3])
        st.metric("🟢 Low Risk", n_low_risk)
    
    with col4:
        st.metric("Total Predictions", len(df_preds))

    # Risk distribution chart
    st.markdown("### Risk Score Distribution")
    if "risk_score" in df_preds.columns:
        fig = st.bar_chart(
            df_preds["risk_score"].value_counts().sort_index(),
            use_container_width=True,
        )
    
    # Detailed predictions table
    st.markdown("### Detailed Results")
    
    # Filter options
    col1, col2, col3 = st.columns(3)
    with col1:
        risk_filter = st.selectbox(
            "Filter by risk level",
            ["All", "High (>0.6)", "Medium (0.3-0.6)", "Low (<0.3)"],
        )
    
    with col2:
        sort_col = st.selectbox(
            "Sort by",
            ["risk_score", "snapshot_date", "cattle_id"],
        )
    
    with col3:
        ascending = st.checkbox("Ascending", value=False)

    # Apply filters
    df_filtered = df_preds.copy()
    if risk_filter == "High (>0.6)":
        df_filtered = df_filtered[df_filtered.get("risk_score", 0) > 0.6]
    elif risk_filter == "Medium (0.3-0.6)":
        df_filtered = df_filtered[(df_filtered.get("risk_score", 0) > 0.3) & (df_filtered.get("risk_score", 0) <= 0.6)]
    elif risk_filter == "Low (<0.3)":
        df_filtered = df_filtered[df_filtered.get("risk_score", 0) <= 0.3]
    
    # Sort
    if sort_col in df_filtered.columns:
        df_filtered = df_filtered.sort_values(sort_col, ascending=ascending)
    
    # Display table with color coding
    st.dataframe(
        df_filtered.head(20),
        use_container_width=True,
        height=400,
    )

    # Detail view
    st.markdown("### 🔍 Detailed Prediction View")
    
    if len(df_filtered) > 0:
        selected_idx = st.selectbox(
            "Select prediction to view details",
            range(len(df_filtered)),
            format_func=lambda i: f"Cattle {df_filtered.iloc[i].get('cattle_id', 'N/A')} - {df_filtered.iloc[i].get('snapshot_date', 'N/A')}"
        )
        
        selected_pred = df_filtered.iloc[selected_idx]
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Cattle ID", selected_pred.get("cattle_id", "N/A"))
        with col2:
            st.metric("Snapshot Date", selected_pred.get("snapshot_date", "N/A"))
        with col3:
            risk_score = selected_pred.get("risk_score", 0)
            st.metric("Risk Score", f"{risk_score:.2f}", delta=None)
        
        # Show model confidence
        if "model_confidence" in selected_pred:
            st.info(f"Model Confidence: {selected_pred['model_confidence']:.2%}")
        
        # Show key features if available
        if "key_features" in selected_pred:
            st.markdown("**Key Features:**")
            features = selected_pred["key_features"]
            if isinstance(features, str):
                features = json.loads(features)
            st.json(features)
        
        # Show SHAP values if available
        if "shap_values" in selected_pred:
            st.markdown("**SHAP Explanations:**")
            shap_data = selected_pred["shap_values"]
            if isinstance(shap_data, str):
                shap_data = json.loads(shap_data)
            st.json(shap_data)

    # Run live prediction
    st.markdown("### 🚀 Run Live Prediction")
    with st.form("live_predict_form"):
        col1, col2 = st.columns(2)
        with col1:
            cattle_id = st.number_input("Cattle ID", min_value=1, value=1)
        with col2:
            snapshot_date = st.date_input("Snapshot Date", value=datetime.now().date())
        
        submit = st.form_submit_button("Run Prediction")
    
    if submit:
        with st.spinner("Running prediction..."):
            try:
                response = requests.post(
                    f"{API_URL}/predict/daily",
                    json={
                        "cattle_id": int(cattle_id),
                        "snapshot_date": snapshot_date.isoformat(),
                    },
                    timeout=30,
                )
                response.raise_for_status()
                pred_result = response.json()
                
                st.success("Prediction completed!")
                st.json(pred_result)
            except Exception as e:
                st.error(f"Prediction failed: {e}")

st.markdown("---")
st.markdown("*Dashboard updates every 5 minutes. Refresh for latest data.*")
