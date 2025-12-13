import sqlite3
import pandas as pd
from datetime import timedelta

DB_PATH = "dev.db"


def load_table(conn, name):
    try:
        return pd.read_sql_query(f"SELECT * FROM {name}", conn)
    except Exception as e:
        print(f"Could not load table {name}: {e}")
        return pd.DataFrame()


def generate_weak_labels():
    conn = sqlite3.connect(DB_PATH)

    cattle = load_table(conn, "cattle")
    obs = load_table(conn, "daily_observations")
    weights = load_table(conn, "weighttracker")

    # Ensure table exists. Our project schema uses columns:
    # (id, cattle_id, disease_code, onset_date, diagnosis_date, label_source, confidence, notes, created_at)
    if "labeled_outcomes" not in load_tables(conn):
        conn.execute("""
            CREATE TABLE labeled_outcomes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                cattle_id INTEGER,
                disease_code VARCHAR,
                onset_date DATE,
                diagnosis_date DATE,
                label_source VARCHAR,
                confidence FLOAT,
                notes TEXT,
                created_at DATETIME
            );
        """)

    rows = []

    for _, row in cattle.iterrows():
        cid = row["id"]   # 🔥 Correct primary key

        # Filter per-cow
        cow_obs = obs[obs.cattle_id == cid]
        cow_weights = weights[weights.cattle_id == cid]

        all_dates = pd.date_range(start="2024-01-01", end="2025-12-31")

        for d in all_dates:
            day = d.date()
            label = 0
            label_source = "normal"

            # Rule 1 — fever, feed refusal, abnormal behaviour
            symptoms = cow_obs[cow_obs.date == str(day)]
            if not symptoms.empty:
                s = symptoms.iloc[0]

                if s["feed_refusal"] == 1 or s["activity"] < 0.4:
                    label = 1
                    label_source = "symptoms"

            # Rule 2 — sudden weight drop
            w_today = cow_weights[cow_weights.date == str(day)]
            w_yesterday = cow_weights[cow_weights.date == str(day - timedelta(days=1))]

            if not w_today.empty and not w_yesterday.empty:
                if w_today.weight_kg.iloc[0] < 0.95 * w_yesterday.weight_kg.iloc[0]:
                    label = 1
                    label_source = "weight_drop"

            rows.append([cid, day, label, label_source])

    # Map our simple label into the project schema: use `disease_code` and `diagnosis_date`
    df = pd.DataFrame(rows, columns=["cattle_id", "label_date", "label", "label_source"])  # label_date is a date
    df_out = pd.DataFrame()
    df_out["cattle_id"] = df["cattle_id"].astype(int)
    # encode label==1 as a placeholder disease code 'weak_disease'
    df_out["disease_code"] = df["label"].apply(lambda v: "weak_disease" if int(v) == 1 else None)
    df_out["onset_date"] = df["label_date"]
    df_out["diagnosis_date"] = df["label_date"]
    df_out["label_source"] = df["label_source"]
    df_out["confidence"] = df["label"].apply(lambda v: 0.9 if int(v) == 1 else 0.4)
    df_out["notes"] = "weak_label_generated"
    df_out["created_at"] = pd.Timestamp.now()

    # Append to table using pandas to_sql
    df_out.to_sql("labeled_outcomes", conn, if_exists="append", index=False)

    conn.close()
    print("✅ Weak labels saved successfully.")


def load_tables(conn):
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()
    return [r[0] for r in rows]


if __name__ == "__main__":
    generate_weak_labels()
