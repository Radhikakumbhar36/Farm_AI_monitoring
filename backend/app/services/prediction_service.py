import json
import pandas as pd
import joblib
import numpy as np
import importlib
from datetime import datetime
from sqlalchemy import create_engine
from ..db.session import SessionLocal
from ..db.models import ModelPrediction, FeatureSnapshot
from ml.features.build_features import build_snapshot


def _make_serializable(obj):
    """Recursively convert objects to JSON-serializable primitives."""
    if isinstance(obj, dict):
        return {k: _make_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_make_serializable(v) for v in obj]
    # pandas Timestamp or datetime
    try:
        import pandas as _pd

        if isinstance(obj, _pd.Timestamp):
            return obj.isoformat()
    except Exception:
        pass
    if isinstance(obj, datetime):
        return obj.isoformat()
    # numpy types
    try:
        if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
            return obj.item()
    except Exception:
        pass
    return obj


# Candidate model paths (trained artifacts)
MODEL_CANDIDATES = [
    "ml/models/exports/xgb_classifier.pkl",
    "ml/models/exports/xgb_classifier.joblib",
    "ml/models/xgb_disease_v1.pkl",
    "ml/models/exports/xgb_model.pkl",
]


def _load_model():
    """Load the first available model artifact. Returns a model object (sklearn or xgboost).
    """
    for p in MODEL_CANDIDATES:
        try:
            model = joblib.load(p)
            return model, p
        except Exception:
            continue
    return None, None


def _predict_with_model(model, df):
    """Return probability (0..1) and optional shap values dictionary/list.
    Works with sklearn estimators (predict_proba) and XGBoost objects.
    """
    shap_values = None
    prob = None

    # XGBoost module if available
    try:
        xgb_mod = importlib.import_module("xgboost")
    except Exception:
        xgb_mod = None

    # If model has predict_proba (sklearn or XGBClassifier), use it
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(df)
        prob = float(probs[:, 1].mean()) if probs.ndim == 2 else float(probs.mean())
    elif xgb_mod is not None and isinstance(model, getattr(xgb_mod, "XGBClassifier", object)):
        # xgboost sklearn wrapper
        probs = model.predict_proba(df)
        prob = float(probs[:, 1].mean())
    elif xgb_mod is not None and hasattr(model, "predict") and hasattr(xgb_mod, "DMatrix"):
        # raw xgboost Booster
        dm = xgb_mod.DMatrix(df)
        preds = model.predict(dm)
        prob = float(np.mean(preds))
    else:
        # last resort: model.predict
        try:
            p = model.predict(df)
            prob = float(p.mean())
        except Exception:
            prob = 0.0

    # Try SHAP if available and model compatible
    try:
        shap = importlib.import_module("shap")
        try:
            expl = shap.TreeExplainer(model)
            sv = expl.shap_values(df)
            if hasattr(sv, "tolist"):
                shap_values = sv.tolist()
            else:
                shap_values = [v.tolist() for v in sv]
        except Exception:
            shap_values = None
    except Exception:
        shap_values = None

    return prob, shap_values


def predict_for_snapshot(cattle_id, snapshot_date=None, horizon=3):
    """
    Build snapshot (if missing), run inference with saved model, persist ModelPrediction.
    """
    db = SessionLocal()
    engine = create_engine(__import__("backend.app.config", fromlist=["DATABASE_URL"]).DATABASE_URL)

    try:
        if snapshot_date is None:
            snapshot_date = pd.Timestamp.now().normalize()
        else:
            snapshot_date = pd.to_datetime(snapshot_date).normalize()

        snap = db.query(FeatureSnapshot).filter_by(cattle_id=cattle_id, snapshot_date=snapshot_date).first()
        if snap is None:
            # Build deterministic snapshot and store
            feats = build_snapshot(engine, cattle_id, snapshot_date)
            if not feats:
                return {"error": "could not build snapshot"}
            # Ensure feature_json is JSON-serializable (no pandas.Timestamp / numpy types)
            serial_feats = _make_serializable(feats)
            snap = FeatureSnapshot(
                cattle_id=cattle_id,
                snapshot_date=snapshot_date,
                feature_json=serial_feats,
                feature_hash=None,
                version="v1",
                created_at=datetime.utcnow(),
            )
            db.add(snap)
            db.commit()
            db.refresh(snap)

        features = snap.feature_json
        # Remove non-feature keys and coerce to numeric
        non_feature_keys = {"cattle_id", "snapshot_date"}
        features_clean = {k: v for k, v in features.items() if k not in non_feature_keys}
        df = pd.DataFrame([features_clean]).apply(pd.to_numeric, errors="coerce").fillna(0)

        model, model_path = _load_model()
        if model is None:
            return {"error": "no models available"}

        prob, shap_values = _predict_with_model(model, df)

        mp = ModelPrediction(
            cattle_id=cattle_id,
            model_name=str(model_path or "unknown_model"),
            prediction_date=datetime.utcnow(),
            horizon_days=horizon,
            prediction_json={"prob": prob},
            shap_values=shap_values,
            explanation_text=None,
            alerted=False,
            created_at=datetime.utcnow(),
        )
        db.add(mp)
        db.commit()
        return {"prob": prob, "prediction_id": mp.id, "model": model_path}
    finally:
        db.close()
