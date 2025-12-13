"""
Generate weak labels from alerts, disease history, and treatments.
Use alerts and anomalies as proxies for disease labels.
Saves labeled snapshots ready for ML training.
"""
import json
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

from backend.app.config import DATABASE_URL

LABELS_OUTPUT = Path("ml/data/weak_labels.csv")


def ensure_dirs():
    LABELS_OUTPUT.parent.mkdir(parents=True, exist_ok=True)


def generate_weak_labels(engine, n_labels=300):
    """
    Generate weak labels from:
    1. Alerts table (high severity = disease likely)
    2. Vet interventions / treatments (proxy: alert of medical nature)
    3. Anomaly events (spike in behavior changes, milk drop, refusal)
    
    Returns DataFrame with columns:
    - cattle_id
    - snapshot_date
    - label (0=healthy, 1=diseased)
    - label_source (weak_alert, weak_anomaly, etc.)
    - confidence (0-1)
    """
    ensure_dirs()

    # Query alerts
    alerts_df = pd.read_sql(
        text("""
        SELECT
            cattle_id,
            created_at as snapshot_date,
            alert_type,
            severity,
            CASE
                WHEN severity IN ('critical', 'high') THEN 1
                WHEN severity = 'medium' THEN 0.7
                ELSE 0.3
            END as confidence
        FROM alerts
        WHERE created_at IS NOT NULL
        ORDER BY created_at DESC
        LIMIT :limit
        """),
        engine,
        params={"limit": n_labels},
    )

    if not alerts_df.empty:
        alerts_df["snapshot_date"] = pd.to_datetime(alerts_df["snapshot_date"]).dt.normalize()
        alerts_df["label"] = 1  # Alert = disease present
        alerts_df["label_source"] = "weak_alert"
        print(f"Loaded {len(alerts_df)} alerts")
    else:
        print("No alerts found; generating synthetic positive examples from anomalies...")
        alerts_df = pd.DataFrame()

    # Query cattle with historical anomalies (if available)
    anomaly_df = pd.read_sql(
        text("""
        SELECT
            mp.cattle_id,
            mp.snapshot_date,
            mp.anomaly_score,
            CASE
                WHEN mp.anomaly_score > 2.0 THEN 1
                ELSE 0
            END as label,
            0.6 as confidence
        FROM model_predictions mp
        WHERE mp.anomaly_score > 1.5
        ORDER BY mp.snapshot_date DESC
        LIMIT :limit
        """),
        engine,
        params={"limit": int(n_labels * 0.3)},
    )

    if not anomaly_df.empty:
        anomaly_df["snapshot_date"] = pd.to_datetime(anomaly_df["snapshot_date"]).dt.normalize()
        anomaly_df["label_source"] = "weak_anomaly"
        print(f"Loaded {len(anomaly_df)} anomalies")
    else:
        anomaly_df = pd.DataFrame()

    # Combine
    labels = []
    if not alerts_df.empty:
        labels.append(alerts_df[["cattle_id", "snapshot_date", "label", "label_source", "confidence"]])
    if not anomaly_df.empty:
        labels.append(anomaly_df[["cattle_id", "snapshot_date", "label", "label_source", "confidence"]])

    if not labels:
        print("No data found; creating synthetic labels for demo...")
        # Create synthetic labels for demo
        # Select id as cattle_id to match schema
        cattle_ids = pd.read_sql(
            text("SELECT DISTINCT id AS cattle_id FROM cattle LIMIT 5"),
            engine,
        )["cattle_id"].tolist()

        today = pd.Timestamp.now().normalize()
        synthetic = []
        for cid in cattle_ids:
            for days_ago in [1, 3, 7, 10, 14]:
                snapshot_date = today - timedelta(days=days_ago)
                # 30% disease prevalence in synthetic data
                label = 1 if np.random.random() < 0.3 else 0
                synthetic.append({
                    "cattle_id": cid,
                    "snapshot_date": snapshot_date,
                    "label": label,
                    "label_source": "synthetic_demo",
                    "confidence": 0.5,
                })
        labels_df = pd.DataFrame(synthetic)
    else:
        labels_df = pd.concat(labels, ignore_index=True)

    # Deduplicate (keep highest confidence)
    labels_df = labels_df.sort_values("confidence", ascending=False)
    labels_df = labels_df.drop_duplicates(
        subset=["cattle_id", "snapshot_date"], keep="first"
    )

    # Add metadata
    labels_df["created_at"] = datetime.now()
    labels_df = labels_df.sort_values(["cattle_id", "snapshot_date"])

    print(f"\nGenerated {len(labels_df)} weak labels")
    print(f"Positive (diseased): {(labels_df['label'] == 1).sum()}")
    print(f"Negative (healthy): {(labels_df['label'] == 0).sum()}")
    print(f"Label sources:\n{labels_df['label_source'].value_counts()}")

    # Save
    labels_df.to_csv(LABELS_OUTPUT, index=False)
    print(f"\nSaved to {LABELS_OUTPUT}")

    return labels_df


def insert_labels_to_db(engine, labels_df):
    """
    Insert generated weak labels into the labeled_outcomes table.
    """
    # Prepare insert data
    insert_data = []
    for _, row in labels_df.iterrows():
        # Map to project schema: use diagnosis_date/onset_date and disease_code
        insert_data.append({
            "cattle_id": int(row["cattle_id"]),
            "disease_code": "weak_disease" if int(row.get("label", 0)) == 1 else None,
            "onset_date": row["snapshot_date"],
            "diagnosis_date": row["snapshot_date"],
            "label_source": row["label_source"],
            "confidence": float(row["confidence"]),
            "notes": "generated_weak_label",
            "created_at": row["created_at"],
        })

    # Bulk insert
    with engine.connect() as conn:
        # Check if records exist
        for record in insert_data:
            existing = conn.execute(
                text("""
                SELECT id FROM labeled_outcomes
                WHERE cattle_id = :cid AND diagnosis_date = :ddate
                """),
                {
                    "cid": record["cattle_id"],
                    "ddate": record["diagnosis_date"],
                },
            ).fetchone()

            if not existing:
                conn.execute(
                    text("""
                    INSERT INTO labeled_outcomes
                    (cattle_id, disease_code, onset_date, diagnosis_date, label_source, confidence, notes, created_at)
                    VALUES (:cid, :dcode, :onset, :ddate, :source, :conf, :notes, :created)
                    """),
                    {
                        "cid": record["cattle_id"],
                        "dcode": record.get("disease_code"),
                        "onset": record.get("onset_date"),
                        "ddate": record.get("diagnosis_date"),
                        "source": record["label_source"],
                        "conf": record["confidence"],
                        "notes": record.get("notes", ""),
                        "created": record["created_at"],
                    },
                )
        conn.commit()

    print(f"Inserted {len(insert_data)} labels into labeled_outcomes table")


if __name__ == "__main__":
    engine = create_engine(DATABASE_URL)
    labels_df = generate_weak_labels(engine, n_labels=300)
    insert_labels_to_db(engine, labels_df)
    print("\nWeak labels created successfully!")
