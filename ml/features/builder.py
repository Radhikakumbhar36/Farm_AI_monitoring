import numpy as np
import pandas as pd
from datetime import timedelta
from sqlalchemy import create_engine, text
from backend.app.config import DATABASE_URL


def thi_celsius(T, RH):
    # RH as fraction (0-1)
    T_f = 1.8 * T + 32
    thi_f = T_f - (0.55 - 0.55 * RH) * (T_f - 58)
    return (thi_f - 32) / 1.8


def slope_series(series):
    if len(series) < 2:
        return 0.0
    x = np.arange(len(series))
    try:
        m = np.polyfit(x, series, 1)[0]
    except Exception:
        m = 0.0
    return float(m)


def compute_rolling(df, col, windows=(1, 3, 7, 14)):
    for w in windows:
        df[f"{col}_mean_{w}d"] = df[col].rolling(window=w, min_periods=1).mean()
        df[f"{col}_std_{w}d"] = df[col].rolling(window=w, min_periods=1).std().fillna(0)
        df[f"{col}_slope_{w}d"] = (
            df[col].rolling(window=w, min_periods=2).apply(lambda x: slope_series(x), raw=False)
            .fillna(0)
        )
    return df


def load_table(engine, table, cattle_id, date_col="date"):
    q = f"SELECT * FROM {table} WHERE cattle_id = :cid ORDER BY {date_col}"
    return pd.read_sql(text(q), engine, params={"cid": cattle_id}, parse_dates=[date_col])


def build_snapshot(engine, cattle_id, snapshot_date):
    # snapshot_date: pd.Timestamp or datetime.date
    # Load relevant tables
    weights = pd.read_sql(text("SELECT date, weight_kg FROM weighttracker WHERE cattle_id = :cid ORDER BY date"), engine, params={"cid": cattle_id}, parse_dates=["date"])
    milk = pd.read_sql(text("SELECT date, milk_yield FROM lactationrecords WHERE cattle_id = :cid ORDER BY date"), engine, params={"cid": cattle_id}, parse_dates=["date"])
    feed = pd.read_sql(text("SELECT date, amount_kg, refusal_flag FROM feedconsumptions WHERE cattle_id = :cid ORDER BY date"), engine, params={"cid": cattle_id}, parse_dates=["date"])
    obs = pd.read_sql(text("SELECT date, appetite, activity, behaviour_flags FROM daily_observations WHERE cattle_id = :cid ORDER BY date"), engine, params={"cid": cattle_id}, parse_dates=["date"])
    env = pd.read_sql(text("SELECT date, temperature_c, humidity_pct, thi FROM environment_logs ORDER BY date"), engine, parse_dates=["date"])

    # helper to get last N days series up to snapshot_date
    def tail_series(df, col, days):
        if df.empty:
            return pd.Series([], dtype=float)
        end = pd.to_datetime(snapshot_date)
        start = end - pd.Timedelta(days=days - 1)
        s = df[(df["date"] >= start) & (df["date"] <= end)][col]
        return s.reset_index(drop=True)

    snapshot = {}
    # Weight features
    w7 = tail_series(weights, "weight_kg", 7)
    snapshot["weight_last"] = float(w7.iloc[-1]) if len(w7) > 0 else None
    snapshot["weight_mean_7d"] = float(w7.mean()) if len(w7) > 0 else None
    snapshot["weight_slope_7d"] = float(slope_series(w7.values)) if len(w7) > 0 else 0.0

    # Milk
    m7 = tail_series(milk, "milk_yield", 7)
    snapshot["milk_mean_7d"] = float(m7.mean()) if len(m7) > 0 else None

    # Feed
    f7 = tail_series(feed, "amount_kg", 7)
    snapshot["feed_mean_7d"] = float(f7.mean()) if len(f7) > 0 else None
    snapshot["feed_refusal_count_7d"] = int(tail_series(feed, "refusal_flag", 7).sum()) if len(feed) > 0 else 0

    # Observations
    a3 = tail_series(obs, "appetite", 3)
    snapshot["appetite_mean_3d"] = float(a3.mean()) if len(a3) > 0 else None
    snapshot["activity_mean_3d"] = float(tail_series(obs, "activity", 3).mean()) if len(obs) > 0 else None

    # Environment (farm-level)
    env_row = env[env["date"] == pd.to_datetime(snapshot_date)]
    if not env_row.empty:
        snapshot["temperature_c"] = float(env_row.iloc[0]["temperature_c"]) if env_row.iloc[0].get("temperature_c") is not None else None
        snapshot["humidity_pct"] = float(env_row.iloc[0]["humidity_pct"]) if env_row.iloc[0].get("humidity_pct") is not None else None
        snapshot["thi"] = float(env_row.iloc[0]["thi"]) if env_row.iloc[0].get("thi") is not None else None
    else:
        snapshot["temperature_c"] = None
        snapshot["humidity_pct"] = None
        snapshot["thi"] = None

    # Derived
    if snapshot.get("milk_mean_7d") is not None and snapshot.get("weight_mean_7d") is not None and snapshot.get("feed_mean_7d") is not None:
        snapshot["feed_gain_efficiency_7d"] = (snapshot["weight_slope_7d"] * 7) / (snapshot["feed_mean_7d"] + 1e-6)
    else:
        snapshot["feed_gain_efficiency_7d"] = None

    # minimal anomaly score (z-score based)
    z_terms = []
    if snapshot.get("weight_mean_7d") is not None:
        z_terms.append((snapshot["weight_mean_7d"] - snapshot["weight_mean_7d"]) / 1.0)
    snapshot["anomaly_score"] = float(np.sqrt(sum([t * t for t in z_terms]))) if z_terms else 0.0

    return snapshot


if __name__ == "__main__":
    engine = create_engine(DATABASE_URL)
    print(build_snapshot(engine, cattle_id=1, snapshot_date=pd.Timestamp("2025-01-01")))
