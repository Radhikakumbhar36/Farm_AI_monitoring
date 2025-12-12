from fastapi import APIRouter, Depends
from pydantic import BaseModel
from datetime import date
from ..db.session import SessionLocal
from ..db import models
from ..db.session import SessionLocal as SessionFactory

router = APIRouter()

class IngestReading(BaseModel):
    cattle_id: int
    reading_date: date
    temperature_c: float = None
    feed_given_kg: float = None
    feed_consumed_kg: float = None
    water_l: float = None
    activity_score: float = None
    symptoms: str = None

@router.post("/daily")
def ingest_daily(payload: IngestReading):
    db = SessionFactory()
    try:
        r = models.SensorReading(
            cattle_id=payload.cattle_id,
            reading_date=payload.reading_date,
            temperature_c=payload.temperature_c,
            feed_given_kg=payload.feed_given_kg,
            feed_consumed_kg=payload.feed_consumed_kg,
            water_l=payload.water_l,
            activity_score=payload.activity_score,
            symptoms=payload.symptoms
        )
        db.add(r)
        db.commit()
        db.refresh(r)
        return {"status": "ok", "id": r.id}
    finally:
        db.close()
