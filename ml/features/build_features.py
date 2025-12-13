"""
Deterministic feature builder: reads DB tables, writes Parquet snapshots with
metadata (scalers, windows, feature names). Supports batch processing and
incremental updates.
"""
import os
import json
import pickle
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text
from sklearn.preprocessing import StandardScaler
import joblib

from backend.app.config import DATABASE_URL


# Output paths
SNAPSHOTS_DIR = Path("ml/features/snapshots")
METADATA_DIR = Path("ml/features/metadata")
WINDOWS = (1, 3, 7, 14)  # Days for rolling windows


def ensure_dirs():
    """Create output directories if they don't exist."""
    SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)


def thi_celsius(T, RH):
    """Temperature-Humidity Index in Celsius."""
    if pd.isna(T) or pd.isna(RH):
        return np.nan
    T_f = 1.8 * T + 32
    thi_f = T_f - (0.55 - 0.55 * RH) * (T_f - 58)
    return (thi_f - 32) / 1.8


def slope_series(series):
    """Compute linear trend slope."""
    # Accept both pandas Series and numpy arrays
    try:
        if not isinstance(series, pd.Series):
            series = pd.Series(series)
    except Exception:
        # Fallback: coerce to numpy array then to Series
        series = pd.Series(np.asarray(series))

    if len(series) < 2 or series.isna().all():
        return 0.0
    try:
        mask = ~series.isna()
        if mask.sum() < 2:
            return 0.0
        x = np.arange(len(series))[mask]
        y = series.values[mask]
        m = np.polyfit(x, y, 1)[0]
        return float(m)
    except Exception:
        return 0.0


def compute_rolling(df, col, windows=WINDOWS):
    """Add rolling mean/std/slope for a column."""
    for w in windows:
        df[f"{col}_mean_{w}d"] = df[col].rolling(window=w, min_periods=1).mean()
        df[f"{col}_std_{w}d"] = df[col].rolling(window=w, min_periods=1).std().fillna(0)
        df[f"{col}_slope_{w}d"] = (
            df[col].rolling(window=w, min_periods=2).apply(
                lambda x: slope_series(x), raw=False
            ).fillna(0)
        )
    return df


def load_table(engine, table, cattle_id, date_col="date", limit_days=30):
    """Load table data for a cattle_id, last N days."""
    q = f"""
    SELECT * FROM {table}
    WHERE cattle_id = :cid
      AND {date_col} >= datetime('now', '-{limit_days} days')
    ORDER BY {date_col} ASC
    """
    try:
        return pd.read_sql(
            text(q),
            engine,
            params={"cid": cattle_id},
            parse_dates=[date_col],
        )
    except Exception:
        return pd.DataFrame()


def build_snapshot(engine, cattle_id, snapshot_date, windows=WINDOWS):
    """
    Build a single feature snapshot for one animal on one date.
    Returns a dict of features ready for ML.
    """
    snapshot_date = pd.to_datetime(snapshot_date)
    snapshot = {
        "cattle_id": cattle_id,
        "snapshot_date": snapshot_date,
    }

    # Load data (last 30 days to compute rolling stats)
    weights = pd.read_sql(
        text(
            """
        SELECT date, weight_kg FROM weighttracker
        WHERE cattle_id = :cid AND date >= datetime('now', '-30 days')
        ORDER BY date ASC
        """
        ),
        engine,
        params={"cid": cattle_id},
        parse_dates=["date"],
    )
    milk = pd.read_sql(
        text(
            """
        SELECT date, milk_yield FROM lactationrecords
        WHERE cattle_id = :cid AND date >= datetime('now', '-30 days')
        ORDER BY date ASC
        """
        ),
        engine,
        params={"cid": cattle_id},
        parse_dates=["date"],
    )
    feed = pd.read_sql(
        text(
            """
        SELECT date, amount_kg, refusal_flag FROM feedconsumptions
        WHERE cattle_id = :cid AND date >= datetime('now', '-30 days')
        ORDER BY date ASC
        """
        ),
        engine,
        params={"cid": cattle_id},
        parse_dates=["date"],
    )
    obs = pd.read_sql(
        text(
            """
        SELECT date, appetite, activity, behaviour_flags FROM daily_observations
        WHERE cattle_id = :cid AND date >= datetime('now', '-30 days')
        ORDER BY date ASC
        """
        ),
        engine,
        params={"cid": cattle_id},
        parse_dates=["date"],
    )
    env = pd.read_sql(
        text(
            """
        SELECT date, temperature_c, humidity_pct, thi FROM environment_logs
        WHERE date >= datetime('now', '-30 days')
        ORDER BY date ASC
        """
        ),
        engine,
        parse_dates=["date"],
    )

    # Helper: extract last N days data
    def tail_series(df, col, days):
        if df.empty or col not in df.columns:
            return pd.Series([], dtype=float)
        end = snapshot_date
        start = end - timedelta(days=days - 1)
        s = df[(df["date"] >= start) & (df["date"] <= end)][col]
        return s.reset_index(drop=True)

    # Weight features
    for w in windows:
        w_series = tail_series(weights, "weight_kg", w)
        if len(w_series) > 0:
            snapshot[f"weight_mean_{w}d"] = float(w_series.mean())
            snapshot[f"weight_std_{w}d"] = float(w_series.std()) if len(w_series) > 1 else 0.0
            snapshot[f"weight_slope_{w}d"] = slope_series(w_series.values)
        else:
            snapshot[f"weight_mean_{w}d"] = 0.0
            snapshot[f"weight_std_{w}d"] = 0.0
            snapshot[f"weight_slope_{w}d"] = 0.0

    # Milk features
    for w in windows:
        m_series = tail_series(milk, "milk_yield", w)
        if len(m_series) > 0:
            snapshot[f"milk_mean_{w}d"] = float(m_series.mean())
            snapshot[f"milk_std_{w}d"] = float(m_series.std()) if len(m_series) > 1 else 0.0
        else:
            snapshot[f"milk_mean_{w}d"] = 0.0
            snapshot[f"milk_std_{w}d"] = 0.0

    # Feed features
    for w in windows:
        f_series = tail_series(feed, "amount_kg", w)
        if len(f_series) > 0:
            snapshot[f"feed_mean_{w}d"] = float(f_series.mean())
            snapshot[f"feed_std_{w}d"] = float(f_series.std()) if len(f_series) > 1 else 0.0
        else:
            snapshot[f"feed_mean_{w}d"] = 0.0
            snapshot[f"feed_std_{w}d"] = 0.0

    # Feed refusal
    f_refusal = tail_series(feed, "refusal_flag", 7)
    snapshot["feed_refusal_count_7d"] = int(f_refusal.sum()) if len(f_refusal) > 0 else 0
    snapshot["feed_refusal_pct_7d"] = (
        float(f_refusal.sum() / len(f_refusal)) if len(f_refusal) > 0 else 0.0
    )

    # Observation features
    for w in [3, 7]:
        a_series = tail_series(obs, "appetite", w)
        act_series = tail_series(obs, "activity", w)
        if len(a_series) > 0:
            snapshot[f"appetite_mean_{w}d"] = float(a_series.mean())
        else:
            snapshot[f"appetite_mean_{w}d"] = 0.0
        if len(act_series) > 0:
            snapshot[f"activity_mean_{w}d"] = float(act_series.mean())
        else:
            snapshot[f"activity_mean_{w}d"] = 0.0

    # Environment (farm-level, use closest date)
    if not env.empty:
        env_row = env[env["date"] <= snapshot_date].iloc[-1:] if len(
            env[env["date"] <= snapshot_date]
        ) > 0 else env.iloc[0:1]
        if not env_row.empty:
            snapshot["temperature_c"] = float(env_row.iloc[0]["temperature_c"] or 0.0)
            snapshot["humidity_pct"] = float(env_row.iloc[0]["humidity_pct"] or 0.0)
            snapshot["thi"] = float(env_row.iloc[0]["thi"] or 0.0)
    else:
        snapshot["temperature_c"] = 0.0
        snapshot["humidity_pct"] = 0.0
        snapshot["thi"] = 0.0

    # Derived features
    if (
        snapshot.get("milk_mean_7d", 0) > 0
        and snapshot.get("weight_mean_7d", 0) > 0
        and snapshot.get("feed_mean_7d", 0) > 0
    ):
        weight_change = snapshot.get("weight_slope_7d", 0.0) * 7  # 7-day change
        snapshot["feed_efficiency_7d"] = weight_change / (snapshot["feed_mean_7d"] + 1e-6)
    else:
        snapshot["feed_efficiency_7d"] = 0.0

    # Simple anomaly score (z-score of recent changes)
    anomaly_terms = []
    if len(weights) >= 7:
        recent_weights = tail_series(weights, "weight_kg", 7)
        if len(recent_weights) > 1:
            anomaly_terms.append(slope_series(recent_weights.values) ** 2)
    snapshot["anomaly_score"] = float(np.sqrt(sum(anomaly_terms))) if anomaly_terms else 0.0

    return snapshot


def build_and_save_snapshots(
    engine,
    cattle_ids=None,
    start_date=None,
    end_date=None,
    windows=WINDOWS,
    normalize=True,
):
    """
    Build and save Parquet snapshots for multiple animals and dates.
    Optionally normalize and save scaler metadata.
    """
    ensure_dirs()

    # Get all cattle if not specified
    if cattle_ids is None:
        # Some schemas use `id` as primary key on cattle table; select id AS cattle_id
        cattle_ids = pd.read_sql(
            text("SELECT DISTINCT id AS cattle_id FROM cattle ORDER BY id"),
            engine,
        )["cattle_id"].tolist()

    # Date range
    if end_date is None:
        end_date = pd.Timestamp.now().normalize()
    if start_date is None:
        start_date = end_date - timedelta(days=30)

    start_date = pd.to_datetime(start_date)
    end_date = pd.to_datetime(end_date)

    print(f"Building snapshots for {len(cattle_ids)} cattle from {start_date} to {end_date}")

    all_snapshots = []
    date_range = pd.date_range(start_date, end_date, freq="D")

    for cattle_id in cattle_ids:
        for snapshot_date in date_range:
            try:
                snapshot = build_snapshot(engine, cattle_id, snapshot_date, windows=windows)
                all_snapshots.append(snapshot)
            except Exception as e:
                print(f"Error building snapshot for cattle {cattle_id} on {snapshot_date}: {e}")
                continue

    if not all_snapshots:
        print("No snapshots built!")
        return None

    df_snapshots = pd.DataFrame(all_snapshots)
    print(f"Built {len(df_snapshots)} snapshots with shape {df_snapshots.shape}")
    print(f"Columns: {list(df_snapshots.columns)}")

    # Normalize features (exclude cattle_id, snapshot_date)
    feature_cols = [c for c in df_snapshots.columns if c not in ["cattle_id", "snapshot_date"]]
    scaler_metadata = {}

    if normalize:
        scaler = StandardScaler()
        df_snapshots[feature_cols] = scaler.fit_transform(df_snapshots[feature_cols])
        scaler_metadata = {
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
            "feature_names": feature_cols,
            "windows": windows,
            "build_date": datetime.now().isoformat(),
        }
        print(f"Normalized {len(feature_cols)} features")

    # Save Parquet
    snapshot_file = SNAPSHOTS_DIR / f"snapshots_{start_date.strftime('%Y%m%d')}_{end_date.strftime('%Y%m%d')}.parquet"
    df_snapshots.to_parquet(snapshot_file)
    print(f"Saved snapshots to {snapshot_file}")

    # Save metadata
    metadata_file = METADATA_DIR / f"metadata_{start_date.strftime('%Y%m%d')}_{end_date.strftime('%Y%m%d')}.json"
    with open(metadata_file, "w") as f:
        json.dump(scaler_metadata, f, indent=2)
    print(f"Saved metadata to {metadata_file}")

    return df_snapshots, scaler_metadata


if __name__ == "__main__":
    engine = create_engine(DATABASE_URL)
    df, meta = build_and_save_snapshots(
        engine,
        start_date=pd.Timestamp("2025-01-01"),
        end_date=pd.Timestamp.now(),
        normalize=True,
    )
    print("\nSnapshot summary:")
    print(df.describe())
