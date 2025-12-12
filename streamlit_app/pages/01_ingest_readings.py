"""Ingest daily readings via the backend API."""
import streamlit as st
import requests
from datetime import date
from urllib.parse import urljoin
import os

load_dotenv = __import__('dotenv').load_dotenv
load_dotenv()

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.title("Ingest Daily Readings")

st.write("Submit daily health and feed readings for a cattle.")

cattle_id = st.number_input("Cattle ID", min_value=1, value=1)
reading_date = st.date_input("Reading date", value=date.today())
temperature_c = st.number_input("Temperature (°C)", min_value=30.0, max_value=42.0, value=37.5)
feed_given_kg = st.number_input("Feed given (kg)", min_value=0.0, value=10.0)
feed_consumed_kg = st.number_input("Feed consumed (kg)", min_value=0.0, value=9.5)
water_l = st.number_input("Water consumed (L)", min_value=0.0, value=30.0)
activity_score = st.slider("Activity score (0-1)", min_value=0.0, max_value=1.0, value=0.8)
symptoms = st.text_area("Symptoms (if any)", value="")

if st.button("Submit Reading"):
    payload = {
        "cattle_id": int(cattle_id),
        "reading_date": reading_date.isoformat(),
        "temperature_c": temperature_c,
        "feed_given_kg": feed_given_kg,
        "feed_consumed_kg": feed_consumed_kg,
        "water_l": water_l,
        "activity_score": activity_score,
        "symptoms": symptoms if symptoms else None,
    }
    try:
        r = requests.post(urljoin(API_URL, "/ingest/daily"), json=payload, timeout=10)
        r.raise_for_status()
        res = r.json()
        st.success(f"Reading submitted! ID: {res.get('id')}")
    except Exception as e:
        st.error(f"Failed to submit: {e}")

st.caption("Make sure the backend is running.")
