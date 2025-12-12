import os
import json
from pathlib import Path

import streamlit as st
import pandas as pd
import requests
from urllib.parse import urljoin

from dotenv import load_dotenv

load_dotenv()

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")


def api_get(path, params=None):
    try:
        r = requests.get(urljoin(API_URL, path), params=params, timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"API request failed: {e}")
        return None


def api_post(path, json_payload=None):
    try:
        r = requests.post(urljoin(API_URL, path), json=json_payload, timeout=15)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"API request failed: {e}")
        return None


st.set_page_config(layout="wide")
st.title("GoDhan AI — Local Dashboard")

col1, col2 = st.columns([2, 1])

with col1:
    st.header("Cattle & Snapshots")
    cattle = api_get("/api/cattle/") or []
    if not cattle:
        st.info("No cattle found. Run `scripts/seed_sample_data.py` to create demo data or ensure backend is running.")
    else:
        df = pd.DataFrame(cattle)
        st.dataframe(df)
        cattle_sel = st.selectbox("Select cattle id", options=df["id"].tolist())

        snaps = api_get(f"/api/cattle/{cattle_sel}/snapshots") or []
        if not snaps:
            st.write("No snapshots found for selected cattle.")
        else:
            st.write("Feature snapshots")
            s_df = pd.DataFrame(snaps)
            st.dataframe(s_df)
            snap_sel = st.selectbox("Select snapshot id", options=s_df["id"].tolist())
            feat = api_get(f"/api/cattle/snapshots/{snap_sel}") or {}
            if feat.get("feature_json"):
                st.subheader("Feature JSON")
                st.json(feat["feature_json"]) 

    st.markdown("---")
    st.header("RAG — Ask for recommendations")
    q = st.text_area("Question for the vet assistant", value="What are early signs of mastitis and recommended actions?")
    top_k = st.slider("Top K", min_value=1, max_value=10, value=3)
    if st.button("Run RAG"):
        res = api_post("/api/rag/query", json_payload={"question": q, "top_k": top_k})
        if res:
            for hit in res:
                st.subheader(f"Score: {hit.get('score'):.3f}")
                st.write(hit.get("content")[:2000])

with col2:
    st.header("Predictions")
    preds = api_get("/api/cattle/predictions") or []
    if not preds:
        st.write("No predictions yet.")
    else:
        st.dataframe(pd.DataFrame(preds))

    st.markdown("---")
    st.subheader("Run Prediction")
    cattle_for_pred = st.number_input("Cattle id", min_value=1, value=1)
    snapshot_date = st.date_input("Snapshot date (if blank, backend will use latest)")
    horizon = st.number_input("Horizon days", min_value=1, max_value=30, value=3)

    if st.button("Run prediction via API"):
        payload = {"cattle_id": int(cattle_for_pred), "snapshot_date": snapshot_date.isoformat(), "horizon_days": int(horizon)}
        res = api_post("/predict", json_payload=payload)
        if res is not None:
            st.json(res)

st.caption("Make sure the backend is running (`uvicorn backend.app.main:app --reload --port 8000`). Set `API_URL` env var to point to backend if different.")
import os
import json
from pathlib import Path

import streamlit as st
import pandas as pd
import requests
from sqlalchemy import create_engine, text

from dotenv import load_dotenv

load_dotenv()

DB_URL = os.getenv("DATABASE_URL", "sqlite:///./dev.db")
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.title("GoDhan AI — Local Dashboard")

col1, col2 = st.columns([2, 1])

with col1:
	st.header("Cattle & Snapshots")
	engine = create_engine(DB_URL)

	try:
		cattle_df = pd.read_sql(text("SELECT id, tag_id, birth_date, sex, bloodline, breed, status FROM cattle"), engine)
	except Exception:
		cattle_df = pd.DataFrame()

	if cattle_df.empty:
		st.info("No cattle found in DB. Run `scripts/seed_sample_data.py` to create demo data.")
	else:
		st.dataframe(cattle_df)
		cattle_sel = st.selectbox("Select cattle id", options=cattle_df["id"].tolist())

		# show latest snapshot
		try:
			snaps = pd.read_sql(text("SELECT id, cattle_id, snapshot_date, created_at, version FROM feature_snapshot WHERE cattle_id = :cid ORDER BY snapshot_date DESC"), engine, params={"cid": int(cattle_sel)})
		except Exception:
			snaps = pd.DataFrame()

		if snaps.empty:
			st.write("No snapshots found for selected cattle.")
		else:
			st.write("Feature snapshots")
			st.dataframe(snaps)
			snap_sel = st.selectbox("Select snapshot id", options=snaps["id"].tolist())
			feat = pd.read_sql(text("SELECT feature_json FROM feature_snapshot WHERE id = :id"), engine, params={"id": int(snap_sel)})
			if not feat.empty:
				st.subheader("Feature JSON")
				st.json(json.loads(feat.iloc[0]["feature_json"]) if isinstance(feat.iloc[0]["feature_json"], str) else feat.iloc[0]["feature_json"]) 

with col2:
	st.header("Predictions")
	try:
		preds = pd.read_sql(text("SELECT id, cattle_id, model_name, prediction_date, horizon_days, prediction_json, alerted FROM model_predictions ORDER BY prediction_date DESC LIMIT 100"), engine)
	except Exception:
		preds = pd.DataFrame()

	if preds.empty:
		st.write("No predictions yet.")
	else:
		st.dataframe(preds)

	st.markdown("---")
	st.subheader("Run Prediction")
	if 'cattle_sel' in locals():
		cattle_for_pred = cattle_sel
	else:
		cattle_for_pred = st.number_input("Cattle id", min_value=1, value=1)

	snapshot_date = st.date_input("Snapshot date (if blank, backend will use latest)")
	horizon = st.number_input("Horizon days", min_value=1, max_value=30, value=3)

	if st.button("Run prediction via API"):
		payload = {"cattle_id": int(cattle_for_pred), "snapshot_date": snapshot_date.isoformat(), "horizon_days": int(horizon)}
		try:
			r = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
			st.write("Status:", r.status_code)
			st.json(r.json())
		except Exception as e:
			st.error(f"Request failed: {e}")

st.markdown("---")
st.caption("Make sure the backend is running (`uvicorn backend.app.main:app --reload --port 8000`) and `DATABASE_URL` is set to your local DB.")
