"""Seed minimal sample data into SQLite/Postgres for local testing.

This script will:
 - create lightweight tables used by the feature builder (if they don't exist)
 - insert one `cattle` row and several days of weight/feeding/observation/env data
 - call the feature builder and prediction service to exercise the pipeline

Run from repository root:
    $env:DATABASE_URL='sqlite:///./dev.db'
    python ./scripts/seed_sample_data.py
"""
import sys
from pathlib import Path

# Ensure repo root is on sys.path so package imports like `backend.app` work
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))
from datetime import date, timedelta, datetime
import os
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

# Use backend config if available
try:
    from backend.app.config import DATABASE_URL as CFG_DB
    DB_URL = os.getenv("DATABASE_URL") or CFG_DB
except Exception:
    DB_URL = os.getenv("DATABASE_URL", "sqlite:///./dev.db")


engine = create_engine(DB_URL)
Session = sessionmaker(bind=engine)


def ensure_tables():
    # create lightweight tables expected by ml/features/builder.py
    from datetime import timezone
    with engine.begin() as conn:
        conn.execute(text("""
        CREATE TABLE IF NOT EXISTS cattle (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tag_id TEXT,
            birth_date DATE,
            sex TEXT,
            bloodline TEXT,
            breed TEXT,
            owner_id INTEGER,
            status TEXT,
            created_at DATETIME
        )
        """))

        conn.execute(text("""
        CREATE TABLE IF NOT EXISTS weighttracker (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            cattle_id INTEGER,
            date DATE,
            weight_kg FLOAT
        )
        """))

        conn.execute(text("""
        CREATE TABLE IF NOT EXISTS lactationrecords (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            cattle_id INTEGER,
            date DATE,
            milk_yield FLOAT
        )
        """))

        conn.execute(text("""
        CREATE TABLE IF NOT EXISTS feedconsumptions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            cattle_id INTEGER,
            date DATE,
            amount_kg FLOAT,
            refusal_flag INTEGER
        )
        """))

        conn.execute(text("""
        CREATE TABLE IF NOT EXISTS daily_observations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            cattle_id INTEGER,
            date DATE,
            appetite FLOAT,
            activity FLOAT,
            behaviour_flags TEXT
        )
        """))

        conn.execute(text("""
        CREATE TABLE IF NOT EXISTS environment_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            farm_id INTEGER,
            date DATE,
            temperature_c FLOAT,
            humidity_pct FLOAT,
            rainfall_mm FLOAT,
            thi FLOAT
        )
        """))


def seed_data(cattle_id=1, days=14):
    today = date.today()
    with engine.begin() as conn:
        # insert cattle if not exists
        r = conn.execute(text("SELECT id FROM cattle WHERE id = :id"), {"id": cattle_id}).fetchone()
        if r is None:
            conn.execute(
                text("INSERT INTO cattle (id, tag_id, birth_date, sex, bloodline, breed, owner_id, status, created_at) VALUES (:id, :tag, :bd, :sex, :bloodline, :breed, :owner, :status, :created)"),
                {
                    "id": cattle_id,
                    "tag": f"TAG{cattle_id}",
                    "bd": today - timedelta(days=365 * 2),
                    "sex": "F",
                    "bloodline": "A1",
                    "breed": "Local",
                    "owner": 1,
                    "status": "active",
                    "created": datetime.now(timezone.utc),
                },
            )

        # insert weights, feed, milk, observations, environment
        for i in range(days):
            d = today - timedelta(days=(days - 1 - i))
            w = 300 + i * 0.1  # slight trend
            conn.execute(text("INSERT INTO weighttracker (cattle_id, date, weight_kg) VALUES (:cid, :d, :w)"), {"cid": cattle_id, "d": d, "w": w})
            conn.execute(text("INSERT INTO lactationrecords (cattle_id, date, milk_yield) VALUES (:cid, :d, :m)"), {"cid": cattle_id, "d": d, "m": 8.0 + (i % 3) * 0.2})
            conn.execute(text("INSERT INTO feedconsumptions (cattle_id, date, amount_kg, refusal_flag) VALUES (:cid, :d, :a, :r)"), {"cid": cattle_id, "d": d, "a": 10.0 + ((i % 5) * 0.1), "r": 0})
            conn.execute(text("INSERT INTO daily_observations (cattle_id, date, appetite, activity, behaviour_flags) VALUES (:cid, :d, :app, :act, :bf)"), {"cid": cattle_id, "d": d, "app": 1.0, "act": 0.8, "bf": None})

        # insert environment logs for last day
        envd = today
        conn.execute(text("INSERT INTO environment_logs (farm_id, date, temperature_c, humidity_pct, rainfall_mm, thi) VALUES (:fid, :d, :t, :h, :r, :thi)"), {"fid": 1, "d": envd, "t": 28.0, "h": 0.6, "r": 0.0, "thi": 75.0})


def run_pipeline(cattle_id=1):
    # Build snapshot and call prediction service
    print("Building snapshot and running prediction (this will attempt to load the dummy model)...")
    try:
        # import local services via package context
        from backend.app.services.feature_service import build_and_store_snapshot
        from backend.app.services.prediction_service import predict_for_snapshot
    except Exception as e:
        print("Error importing services:", e)
        return

    snapshot_date = date.today()
    snap = build_and_store_snapshot(cattle_id, snapshot_date)
    print("Snapshot stored id:", getattr(snap, "id", None))

    res = predict_for_snapshot(cattle_id, snapshot_date, horizon=3)
    print("Prediction result:", res)


if __name__ == "__main__":
    ensure_tables()
    seed_data()
    run_pipeline()
