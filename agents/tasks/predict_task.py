"""
Celery tasks for ML pipeline:
- predict_task: runs feature building → model prediction → RAG explanation → alert
- retrain_task: rebuilds features, retrains models (daily)
"""
import logging
from datetime import datetime, timedelta
import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text
from celery import shared_task
from dotenv import load_dotenv

load_dotenv()

from backend.app.config import DATABASE_URL
from ml.features.build_features import build_snapshot
from backend.app.services.prediction_service import predict_for_snapshot
from backend.app.api.rag import query_rag

logger = logging.getLogger(__name__)


@shared_task(bind=True, max_retries=3)
def predict_task(self, cattle_id, snapshot_date=None):
    """
    Main prediction task:
    1. Build feature snapshot
    2. Run model inference
    3. Query RAG for explanation
    4. Create alert if high risk
    """
    if snapshot_date is None:
        snapshot_date = datetime.now().date()

    snapshot_date = pd.to_datetime(snapshot_date)
    logger.info(f"Starting prediction task for cattle {cattle_id} on {snapshot_date}")

    try:
        engine = create_engine(DATABASE_URL)

        # 1. Build features
        try:
            snapshot = build_snapshot(engine, cattle_id, snapshot_date)
            logger.info(f"Built snapshot with {len(snapshot)} features")
        except Exception as e:
            logger.error(f"Feature building failed: {e}")
            raise self.retry(exc=e, countdown=60)

        # 2. Run prediction
        try:
            prediction_result = predict_for_snapshot(engine, cattle_id, snapshot_date)
            logger.info(f"Prediction result: {prediction_result}")
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            raise self.retry(exc=e, countdown=60)

        # 3. Query RAG for explanation if high risk
        if prediction_result.get("risk_score", 0) > 0.5:
            try:
                rag_query = f"disease in cattle with symptoms {prediction_result.get('key_features', [])}"
                rag_result = query_rag(rag_query)
                explanation = rag_result.get("explanation", "")
                logger.info(f"RAG explanation: {explanation[:100]}...")
            except Exception as e:
                logger.warning(f"RAG query failed (non-fatal): {e}")
                explanation = None

            # 4. Create alert
            try:
                with engine.connect() as conn:
                    conn.execute(
                        text("""
                        INSERT INTO alerts
                        (cattle_id, alert_type, severity, message, source_model, status, created_at)
                        VALUES (:cid, :atype, :sev, :msg, :source, :status, :created)
                        """),
                        {
                            "cid": cattle_id,
                            "atype": "high_disease_risk",
                            "sev": "critical" if prediction_result.get("risk_score", 0) > 0.7 else "high",
                            "msg": f"Disease risk score: {prediction_result.get('risk_score', 0):.2f}. "
                                   f"{explanation or 'See prediction details.'}",
                            "source": "xgboost_classifier",
                            "status": "open",
                            "created": datetime.now(),
                        },
                    )
                    conn.commit()
                logger.info(f"Created alert for cattle {cattle_id}")
            except Exception as e:
                logger.error(f"Alert creation failed: {e}")

        return {
            "cattle_id": cattle_id,
            "snapshot_date": str(snapshot_date),
            "status": "success",
            "prediction": prediction_result,
        }

    except Exception as e:
        logger.error(f"Task failed: {e}")
        raise


@shared_task(bind=True)
def daily_batch_predict(self):
    """
    Run daily batch predictions for all cattle.
    """
    logger.info("Starting daily batch predictions")

    try:
        engine = create_engine(DATABASE_URL)
        cattle_ids = pd.read_sql(
            text("SELECT DISTINCT cattle_id FROM cattle ORDER BY cattle_id"),
            engine,
        )["cattle_id"].tolist()

        logger.info(f"Predicting for {len(cattle_ids)} cattle")

        results = []
        for cattle_id in cattle_ids:
            try:
                task_result = predict_task.delay(cattle_id)
                results.append(task_result.id)
            except Exception as e:
                logger.error(f"Failed to queue prediction for cattle {cattle_id}: {e}")

        return {
            "status": "success",
            "n_cattle": len(cattle_ids),
            "task_ids": results,
        }

    except Exception as e:
        logger.error(f"Daily batch prediction failed: {e}")
        raise


@shared_task(bind=True)
def retrain_models(self):
    """
    Daily model retraining task:
    1. Build fresh feature snapshots
    2. Load new labels
    3. Retrain XGBoost and IsolationForest
    4. Backup old models, deploy new ones
    """
    logger.info("Starting model retraining")

    try:
        from ml.features.build_features import build_and_save_snapshots
        from ml.training.train_classifier import (
            load_training_data,
            train_isolation_forest,
            train_xgboost_classifier,
            save_training_metadata,
        )

        engine = create_engine(DATABASE_URL)

        # 1. Build new snapshots
        logger.info("Building feature snapshots...")
        df_snapshots, scaler_meta = build_and_save_snapshots(
            engine,
            start_date=pd.Timestamp.now() - timedelta(days=7),
            end_date=pd.Timestamp.now(),
            normalize=True,
        )
        logger.info(f"Built {len(df_snapshots)} snapshots")

        # 2. Load training data
        logger.info("Loading training data...")
        X, y, groups, feature_cols = load_training_data(engine)
        logger.info(f"Loaded {len(X)} training examples")

        # 3. Retrain
        logger.info("Training IsolationForest...")
        train_isolation_forest(X)

        logger.info("Training XGBoost classifier...")
        train_xgboost_classifier(X, y, groups, feature_cols)

        logger.info("Saving metadata...")
        save_training_metadata(feature_cols)

        logger.info("✅ Retraining complete")
        return {
            "status": "success",
            "snapshots_built": len(df_snapshots),
            "training_examples": len(X),
        }

    except Exception as e:
        logger.error(f"Retraining failed: {e}")
        raise


if __name__ == "__main__":
    # Test task
    result = predict_task.delay(cattle_id=1)
    print(f"Task ID: {result.id}")
