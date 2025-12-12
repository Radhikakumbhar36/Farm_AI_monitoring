"""Unit tests for prediction service."""
import pytest
from datetime import date, datetime
from pathlib import Path
import sys
import json

repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from backend.app.db.session import Base
from backend.app.db import models


@pytest.fixture
def test_db():
    """Create an in-memory SQLite test database."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    return engine


def test_predict_with_no_snapshot(test_db):
    """Test that predict returns error when snapshot is missing."""
    from backend.app.services.prediction_service import predict_for_snapshot
    
    # Mock SessionLocal to use test_db
    from unittest.mock import patch
    Session = sessionmaker(bind=test_db)
    
    with patch('backend.app.services.prediction_service.SessionLocal') as mock_session:
        mock_session.return_value = Session()
        result = predict_for_snapshot(cattle_id=999, snapshot_date=date.today())
        
        assert result.get("error") == "no snapshot"


def test_predict_with_no_models(test_db):
    """Test that predict returns error when models are not available."""
    from backend.app.services.prediction_service import predict_for_snapshot
    from unittest.mock import patch
    
    Session = sessionmaker(bind=test_db)
    db = Session()
    
    # Create a snapshot
    snap = models.FeatureSnapshot(
        cattle_id=1,
        snapshot_date=date.today(),
        feature_json={"weight_last": 300, "milk_mean_7d": 8.0},
        feature_hash=None,
        version="v1",
        created_at=datetime.utcnow(),
    )
    db.add(snap)
    db.commit()
    
    with patch('backend.app.services.prediction_service.SessionLocal') as mock_session:
        mock_session.return_value = db
        # Also mock _load_models to return None
        with patch('backend.app.services.prediction_service._load_models', return_value=None):
            result = predict_for_snapshot(cattle_id=1, snapshot_date=date.today())
            assert result.get("error") == "no models available"


def test_feature_snapshot_creation(test_db):
    """Test that a FeatureSnapshot is created correctly."""
    Session = sessionmaker(bind=test_db)
    db = Session()
    
    snap = models.FeatureSnapshot(
        cattle_id=1,
        snapshot_date=date(2025, 1, 1),
        feature_json={"weight_last": 300.5},
        feature_hash="abc123",
        version="v1",
        created_at=datetime.utcnow(),
    )
    db.add(snap)
    db.commit()
    
    # Retrieve and verify
    retrieved = db.query(models.FeatureSnapshot).filter_by(cattle_id=1).first()
    assert retrieved is not None
    assert retrieved.cattle_id == 1
    assert retrieved.feature_json == {"weight_last": 300.5}
