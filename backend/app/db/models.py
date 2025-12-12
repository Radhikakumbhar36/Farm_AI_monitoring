from sqlalchemy import Column, Integer, String, Date, DateTime, Float, Boolean, JSON, ForeignKey, Text, func
from .session import Base
from sqlalchemy.orm import relationship


class Cattle(Base):
    __tablename__ = "cattle"
    id = Column(Integer, primary_key=True)
    tag_id = Column(String, unique=True, index=True)
    birth_date = Column(Date)
    sex = Column(String)
    sire_id = Column(Integer, ForeignKey("cattle.id"), nullable=True)
    dam_id = Column(Integer, ForeignKey("cattle.id"), nullable=True)
    bloodline = Column(String, index=True)
    breed = Column(String)
    owner_id = Column(Integer, index=True)
    status = Column(String)
    created_at = Column(DateTime)


class FeatureSnapshot(Base):
    __tablename__ = "feature_snapshot"
    id = Column(Integer, primary_key=True)
    cattle_id = Column(Integer, ForeignKey("cattle.id"), index=True)
    snapshot_date = Column(Date, index=True)
    feature_json = Column(JSON)
    feature_hash = Column(String)
    version = Column(String)
    created_at = Column(DateTime)


class ModelPrediction(Base):
    __tablename__ = "model_predictions"
    id = Column(Integer, primary_key=True)
    cattle_id = Column(Integer, ForeignKey("cattle.id"), index=True)
    model_name = Column(String, index=True)
    prediction_date = Column(DateTime, index=True)
    horizon_days = Column(Integer)
    prediction_json = Column(JSON)
    shap_values = Column(JSON)
    explanation_text = Column(Text)
    alerted = Column(Boolean, default=False)
    created_at = Column(DateTime)


class LabeledOutcome(Base):
    __tablename__ = "labeled_outcomes"
    id = Column(Integer, primary_key=True)
    cattle_id = Column(Integer, ForeignKey("cattle.id"), index=True)
    disease_code = Column(String, index=True)
    onset_date = Column(Date)
    diagnosis_date = Column(Date)
    label_source = Column(String)
    confidence = Column(Float)
    notes = Column(Text)
    created_at = Column(DateTime)


class EnvironmentLog(Base):
    __tablename__ = "environment_logs"
    id = Column(Integer, primary_key=True)
    farm_id = Column(Integer, index=True)
    date = Column(Date, index=True)
    temperature_c = Column(Float)
    humidity_pct = Column(Float)
    rainfall_mm = Column(Float)
    thi = Column(Float)
    notes = Column(Text)
    created_at = Column(DateTime)


class BloodlineRisk(Base):
    __tablename__ = "bloodline_risk_table"
    id = Column(Integer, primary_key=True)
    bloodline_name = Column(String, unique=True)
    inbreeding_coefficient = Column(Float)
    ancestry_flags = Column(JSON)
    historical_disease_risk = Column(JSON)
    created_at = Column(DateTime)


class DailyObservation(Base):
    __tablename__ = "daily_observations"
    id = Column(Integer, primary_key=True)
    cattle_id = Column(Integer, ForeignKey("cattle.id"), index=True)
    date = Column(Date, index=True)
    appetite = Column(Float)
    activity = Column(Float)
    behaviour_flags = Column(JSON)
    feed_refusal = Column(Boolean)
    milk_abnormalities = Column(Text)
    diagnosis_confirmation = Column(String)
    caretaker_marker = Column(String)
    notes = Column(Text)
    created_at = Column(DateTime)


class Alert(Base):
    __tablename__ = "alerts"
    id = Column(Integer, primary_key=True)
    cattle_id = Column(Integer, ForeignKey("cattle.id"), index=True)
    alert_type = Column(String)
    severity = Column(String)
    message = Column(Text)
    source_model = Column(String)
    status = Column(String, default="open")
    created_at = Column(DateTime)
