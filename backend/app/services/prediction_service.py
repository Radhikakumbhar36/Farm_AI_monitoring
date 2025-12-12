import json
import pandas as pd
import joblib
import numpy as np
import xgboost as xgb
import shap
from datetime import datetime
from ..db.session import SessionLocal
from ..db.models import ModelPrediction, FeatureSnapshot


MODEL_PATH = "ml/models/xgb_disease_v1.pkl"


def _load_models():
    try:
        models = joblib.load(MODEL_PATH)
    except Exception:
        models = None
    return models


def predict_for_snapshot(cattle_id, snapshot_date, horizon=3):
    db = SessionLocal()
    try:
        snap = db.query(FeatureSnapshot).filter_by(cattle_id=cattle_id, snapshot_date=snapshot_date).first()
        if snap is None:
            return {"error": "no snapshot"}
        features = snap.feature_json
        df = pd.DataFrame([features])
        # Load models and align feature vector length to model expectation
        models = _load_models()
        if not models:
            return {"error": "no models available"}

        def _model_feature_count(m):
            # Try common Booster APIs to get number of features
            try:
                cnt = None
                if hasattr(m, "num_feature") and callable(getattr(m, "num_feature")):
                    cnt = int(m.num_feature())
                elif hasattr(m, "num_features") and callable(getattr(m, "num_features")):
                    cnt = int(m.num_features())
                elif hasattr(m, "num_feature") and isinstance(getattr(m, "num_feature"), int):
                    cnt = int(getattr(m, "num_feature"))
                return cnt
            except Exception:
                return None

        # Use the first model to determine expected feature count if possible
        expected = _model_feature_count(models[0])
        if expected is not None:
            # trim or pad df columns to expected number
            if df.shape[1] > expected:
                df = df.iloc[:, :expected]
            elif df.shape[1] < expected:
                # add zero columns
                for i in range(expected - df.shape[1]):
                    df[f"pad_{i}"] = 0.0

        X = xgb.DMatrix(df)
        preds = [float(m.predict(X)[0]) for m in models]
        prob = float(np.mean(preds))

        # SHAP explanation (use first model)
        shap_values = None
        try:
            explainer = shap.TreeExplainer(models[0])
            # use the same df we predicted on for SHAP
            shap_vals = explainer.shap_values(df)
            # shap may return array or list
            if hasattr(shap_vals, "tolist"):
                shap_values = shap_vals.tolist()
            else:
                shap_values = [v.tolist() for v in shap_vals]
        except Exception:
            shap_values = None

        mp = ModelPrediction(
            cattle_id=cattle_id,
            model_name="xgb_disease_v1",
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
        return {"prob": prob, "prediction_id": mp.id}
    finally:
        db.close()
