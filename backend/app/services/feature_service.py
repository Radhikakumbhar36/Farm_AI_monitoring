from ..config import DATABASE_URL
from sqlalchemy import create_engine
from ..db.session import SessionLocal
from ..db.models import FeatureSnapshot
from datetime import datetime


def _import_builder():
    # import lazily to avoid package import issues when running as scripts
    from ml.features.builder import build_snapshot as _bs

    return _bs


def build_and_store_snapshot(cattle_id, snapshot_date):
    engine = create_engine(DATABASE_URL)
    build_snapshot = _import_builder()
    features = build_snapshot(engine, cattle_id, snapshot_date)
    db = SessionLocal()
    try:
        snap = FeatureSnapshot(
            cattle_id=cattle_id,
            snapshot_date=snapshot_date,
            feature_json=features,
            feature_hash=None,
            version="v1",
            created_at=datetime.utcnow(),
        )
        db.add(snap)
        db.commit()
        db.refresh(snap)
        return snap
    finally:
        db.close()
