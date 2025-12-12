from fastapi import APIRouter, HTTPException
from typing import List
from ..db import models
from ..db.session import SessionLocal

router = APIRouter()


@router.get("/", response_model=List[dict])
def list_cattle():
    db = SessionLocal()
    try:
        rows = db.query(models.Cattle).all()
        res = []
        for r in rows:
            res.append({
                "id": r.id,
                "tag_id": r.tag_id,
                "birth_date": r.birth_date.isoformat() if r.birth_date else None,
                "sex": r.sex,
                "bloodline": r.bloodline,
                "breed": r.breed,
                "status": r.status,
            })
        return res
    finally:
        db.close()


@router.get("/{cattle_id}/snapshots")
def list_snapshots(cattle_id: int):
    db = SessionLocal()
    try:
        snaps = db.query(models.FeatureSnapshot).filter_by(cattle_id=cattle_id).order_by(models.FeatureSnapshot.snapshot_date.desc()).all()
        return [
            {
                "id": s.id,
                "cattle_id": s.cattle_id,
                "snapshot_date": s.snapshot_date.isoformat() if s.snapshot_date else None,
                "version": s.version,
                "created_at": s.created_at.isoformat() if s.created_at else None,
            }
            for s in snaps
        ]
    finally:
        db.close()


@router.get("/snapshots/{snapshot_id}")
def get_snapshot(snapshot_id: int):
    db = SessionLocal()
    try:
        s = db.query(models.FeatureSnapshot).filter_by(id=snapshot_id).first()
        if not s:
            raise HTTPException(status_code=404, detail="snapshot not found")
        return {"id": s.id, "feature_json": s.feature_json}
    finally:
        db.close()


@router.get("/predictions")
def list_predictions(limit: int = 100):
    db = SessionLocal()
    try:
        rows = db.query(models.ModelPrediction).order_by(models.ModelPrediction.prediction_date.desc()).limit(limit).all()
        return [
            {
                "id": r.id,
                "cattle_id": r.cattle_id,
                "model_name": r.model_name,
                "prediction_date": r.prediction_date.isoformat() if r.prediction_date else None,
                "horizon_days": r.horizon_days,
                "prediction_json": r.prediction_json,
                "alerted": r.alerted,
            }
            for r in rows
        ]
    finally:
        db.close()
