"""
Integration tests: end-to-end workflows
"""
import pytest
import json
from pathlib import Path
from datetime import datetime, timedelta
import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from backend.app.main import app, get_db
from backend.app.db.session import SessionLocal
from backend.app.db import models
from backend.app.config import DATABASE_URL
from ml.features.build_features import build_snapshot
from ml.training.train_classifier import load_training_data


# Test client
from fastapi.testclient import TestClient

client = TestClient(app)


@pytest.fixture
def db():
    """Fixture for database session."""
    engine = create_engine(DATABASE_URL)
    models.Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    yield db
    db.close()


@pytest.fixture
def sample_cattle(db: Session):
    """Create sample cattle for testing."""
    cattle = models.Cattle(
        id=1,
        name="Bessie",
        breed="Holstein",
        date_of_birth=datetime(2020, 1, 1),
        health_status="healthy",
    )
    db.add(cattle)
    db.commit()
    db.refresh(cattle)
    return cattle


@pytest.fixture
def sample_readings(db: Session, sample_cattle):
    """Create sample health readings."""
    today = datetime.now().date()
    readings = []
    for i in range(7):
        date = today - timedelta(days=i)
        reading = models.DailyObservation(
            cattle_id=sample_cattle.id,
            date=date,
            appetite=0.8 + 0.1 * i,
            activity=0.75 + 0.05 * i,
            behaviour_flags="normal",
        )
        readings.append(reading)
        db.add(reading)

    # Add weight data
    for i in range(7):
        date = today - timedelta(days=i)
        weight = models.WeightTracker(
            cattle_id=sample_cattle.id,
            date=date,
            weight_kg=450 + 2 * i,
        )
        db.add(weight)

    # Add milk data
    for i in range(7):
        date = today - timedelta(days=i)
        milk = models.LactationRecord(
            cattle_id=sample_cattle.id,
            date=date,
            milk_yield=20 + i,
        )
        db.add(milk)

    # Add feed data
    for i in range(7):
        date = today - timedelta(days=i)
        feed = models.FeedConsumption(
            cattle_id=sample_cattle.id,
            date=date,
            amount_kg=15 + i,
            refusal_flag=0 if i < 5 else 1,
        )
        db.add(feed)

    db.commit()
    return readings


@pytest.fixture
def sample_labels(db: Session, sample_cattle):
    """Create sample labels for training."""
    today = datetime.now().date()
    labels = []
    for i in range(5):
        date = today - timedelta(days=i)
        label = models.LabeledOutcome(
            cattle_id=sample_cattle.id,
            snapshot_date=date,
            outcome="healthy" if i < 3 else "disease",
            label_source="weak_demo",
            confidence=0.8,
        )
        labels.append(label)
        db.add(label)

    db.commit()
    return labels


class TestFeatureBuilder:
    """Test feature snapshot building."""

    def test_build_snapshot(self, sample_cattle, sample_readings):
        """Test building a single snapshot."""
        engine = create_engine(DATABASE_URL)
        snapshot = build_snapshot(engine, sample_cattle.id, datetime.now().date())

        assert snapshot is not None
        assert "cattle_id" in snapshot
        assert "snapshot_date" in snapshot
        assert snapshot["cattle_id"] == sample_cattle.id
        # Check for some expected features
        assert any("weight" in k for k in snapshot.keys())
        assert any("milk" in k for k in snapshot.keys())
        assert any("feed" in k for k in snapshot.keys())


class TestPredictEndpoint:
    """Test /predict endpoint."""

    def test_post_predict(self, sample_cattle, sample_readings):
        """Test POST /predict/daily endpoint."""
        payload = {
            "cattle_id": sample_cattle.id,
            "snapshot_date": datetime.now().date().isoformat(),
        }
        response = client.post("/predict/daily", json=payload)

        # Should return 200 or 400 (if model not available)
        assert response.status_code in [200, 400]
        if response.status_code == 200:
            data = response.json()
            assert "cattle_id" in data
            assert "snapshot_date" in data


class TestCattleAPI:
    """Test cattle management endpoints."""

    def test_get_cattle(self, sample_cattle):
        """Test GET /api/cattle endpoint."""
        response = client.get("/api/cattle/")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)

    def test_get_cattle_snapshots(self, sample_cattle):
        """Test GET /api/cattle/{id}/snapshots endpoint."""
        response = client.get(f"/api/cattle/{sample_cattle.id}/snapshots")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)


class TestRAGEndpoint:
    """Test RAG /api/rag/query endpoint."""

    def test_rag_query(self):
        """Test RAG query endpoint."""
        payload = {"query": "mastitis treatment"}
        response = client.post("/api/rag/query", json=payload)

        # Should return 200 (with or without results)
        assert response.status_code == 200
        data = response.json()
        assert "query" in data


class TestIngestEndpoint:
    """Test ingest endpoint."""

    def test_ingest_daily(self, sample_cattle):
        """Test POST /ingest/daily endpoint."""
        payload = {
            "cattle_id": sample_cattle.id,
            "reading_date": datetime.now().date().isoformat(),
            "temperature_c": 38.5,
            "humidity_pct": 65.0,
            "activity_score": 0.8,
        }
        response = client.post("/ingest/daily", json=payload)

        assert response.status_code in [200, 201]


class TestTrainingPipeline:
    """Test training data loading."""

    def test_load_training_data(self, sample_cattle, sample_readings, sample_labels):
        """Test loading training data."""
        engine = create_engine(DATABASE_URL)

        # Build snapshots first
        from ml.features.build_features import build_and_save_snapshots
        build_and_save_snapshots(
            engine,
            cattle_ids=[sample_cattle.id],
            start_date=pd.Timestamp.now() - timedelta(days=7),
            end_date=pd.Timestamp.now(),
        )

        # Load training data
        X, y, groups, feature_cols = load_training_data(engine)

        assert X.shape[0] > 0
        assert X.shape[1] > 0
        assert len(y) == X.shape[0]
        assert len(feature_cols) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
