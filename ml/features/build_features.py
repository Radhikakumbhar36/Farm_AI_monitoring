import pandas as pd
from datetime import timedelta, date
from backend.app.db.session import SessionLocal
from backend.app.db import models

def build_features_for_cattle(db, cattle_id, as_of_date):
    # Pull last 14 days readings
    rows = db.query(models.SensorReading).filter(
        models.SensorReading.cattle_id==cattle_id,
        models.SensorReading.reading_date <= as_of_date
    ).order_by(models.SensorReading.reading_date.desc()).limit(14).all()

    if not rows:
        return None
    df = pd.DataFrame([{
        "reading_date": r.reading_date,
        "temperature_c": r.temperature_c,
        "feed_consumed_kg": r.feed_consumed_kg,
        "water_l": r.water_l,
        "activity_score": r.activity_score
    } for r in rows])

    features = {}
    features["temp_mean_7d"] = df['temperature_c'].head(7).mean() if 'temperature_c' in df else None
    features["feed_mean_7d"] = df['feed_consumed_kg'].head(7).mean() if 'feed_consumed_kg' in df else None
    return features

if __name__ == "__main__":
    db = SessionLocal()
    feats = build_features_for_cattle(db, cattle_id=1, as_of_date=date.today())
    print(feats)
