"""
Train baseline ML models:
1. IsolationForest for anomaly detection
2. XGBoost classifier for disease prediction

Loads feature snapshots (Parquet), trains models, saves artifacts to ml/models/exports/.
"""
import json
import pickle
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    precision_recall_curve,
    f1_score,
)
import xgboost as xgb
from sqlalchemy import create_engine, text

from backend.app.config import DATABASE_URL

EXPORTS_DIR = Path("ml/models/exports")


def ensure_dirs():
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)


def load_training_data(engine, snapshot_dir="ml/features/snapshots"):
    """
    Load feature snapshots and merge with labels.
    Returns: X (features), y (labels), groups (cattle_id for GroupKFold)
    """
    snapshot_path = Path(snapshot_dir)
    if not snapshot_path.exists():
        print(f"Snapshot dir {snapshot_dir} not found; generating...")
        from ml.features.build_features import build_and_save_snapshots
        build_and_save_snapshots(engine)

    # Load latest snapshot Parquet file
    snapshot_files = list(snapshot_path.glob("snapshots_*.parquet"))
    if not snapshot_files:
        raise FileNotFoundError(f"No snapshot files in {snapshot_dir}")

    snapshot_file = sorted(snapshot_files)[-1]  # Latest
    print(f"Loading features from {snapshot_file.name}")
    X = pd.read_parquet(snapshot_file)
    print(f"Loaded {len(X)} feature vectors, shape: {X.shape}")

    # Load labels
    labels_df = pd.read_sql(
        text("""
        SELECT cattle_id, snapshot_date, outcome
        FROM labeled_outcomes
        WHERE outcome IS NOT NULL
        """),
        engine,
    )
    labels_df["snapshot_date"] = pd.to_datetime(labels_df["snapshot_date"]).dt.normalize()
    print(f"Loaded {len(labels_df)} labels")

    # Merge
    X["snapshot_date"] = pd.to_datetime(X["snapshot_date"]).dt.normalize()
    X = X.merge(
        labels_df,
        on=["cattle_id", "snapshot_date"],
        how="inner"
    )
    print(f"After merge: {len(X)} labeled snapshots")

    if len(X) == 0:
        print("WARNING: No labeled data after merge! Using synthetic labels for demo...")
        X["outcome"] = np.random.choice(["disease", "healthy"], size=len(X), p=[0.3, 0.7])

    # Extract features, labels, groups
    feature_cols = [c for c in X.columns if c not in ["cattle_id", "snapshot_date", "outcome"]]
    X_features = X[feature_cols].fillna(0).values.astype(np.float32)
    y = (X["outcome"] == "disease").astype(int).values
    groups = X["cattle_id"].values

    print(f"Feature matrix shape: {X_features.shape}")
    print(f"Label distribution: {np.bincount(y, minlength=2)}")

    return X_features, y, groups, feature_cols


def train_isolation_forest(X, output_path=None):
    """
    Train IsolationForest for anomaly detection.
    """
    print("\n=== Training IsolationForest ===")
    model = IsolationForest(
        contamination=0.1,  # 10% anomaly rate
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X)

    # Anomaly scores
    anomaly_scores = model.score_samples(X)
    predictions = model.predict(X)  # -1=anomaly, 1=normal

    n_anomalies = (predictions == -1).sum()
    print(f"Detected {n_anomalies} anomalies ({100*n_anomalies/len(X):.1f}%)")

    # Save
    if output_path is None:
        output_path = EXPORTS_DIR / "isolation_forest_model.pkl"
    else:
        output_path = Path(output_path)

    with open(output_path, "wb") as f:
        pickle.dump(model, f)
    print(f"Saved to {output_path}")

    return model


def train_xgboost_classifier(X, y, groups, feature_cols, output_path=None):
    """
    Train XGBoost classifier with GroupKFold cross-validation.
    """
    print("\n=== Training XGBoost Classifier ===")

    # Cross-validation
    gkf = GroupKFold(n_splits=min(5, len(np.unique(groups))))
    cv_scores = []
    all_predictions = []
    all_probs = []

    for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups)):
        print(f"Fold {fold+1}/{gkf.n_splits}...")
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # Train
        model = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            eval_metric="logloss",
            use_label_encoder=False,
        )
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            early_stopping_rounds=20,
            verbose=False,
        )

        # Evaluate
        y_pred = model.predict(X_val)
        y_probs = model.predict_proba(X_val)[:, 1]
        try:
            auc = roc_auc_score(y_val, y_probs)
            f1 = f1_score(y_val, y_pred)
            cv_scores.append((auc, f1))
            print(f"  AUC: {auc:.3f}, F1: {f1:.3f}")
        except Exception as e:
            print(f"  Error computing metrics: {e}")
            cv_scores.append((0.0, 0.0))

        all_predictions.append(y_pred)
        all_probs.append(y_probs)

    # Train final model on all data
    print(f"Mean CV AUC: {np.mean([s[0] for s in cv_scores]):.3f}")
    print("Training final model on full dataset...")
    model_final = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric="logloss",
        use_label_encoder=False,
    )
    model_final.fit(X, y, verbose=False)

    # Feature importance
    feature_importance = pd.DataFrame({
        "feature": feature_cols,
        "importance": model_final.feature_importances_,
    }).sort_values("importance", ascending=False)
    print("\nTop 10 features:")
    print(feature_importance.head(10).to_string(index=False))

    # Save
    if output_path is None:
        output_path = EXPORTS_DIR / "xgb_classifier.pkl"
    else:
        output_path = Path(output_path)

    with open(output_path, "wb") as f:
        pickle.dump(model_final, f)
    print(f"\nSaved to {output_path}")

    # Save feature importance
    importance_path = EXPORTS_DIR / "xgb_feature_importance.json"
    feature_importance.to_json(importance_path)
    print(f"Saved feature importance to {importance_path}")

    return model_final, feature_importance


def save_training_metadata(feature_cols):
    """
    Save training metadata (feature names, build date) for inference.
    """
    metadata = {
        "feature_columns": feature_cols,
        "n_features": len(feature_cols),
        "trained_at": datetime.now().isoformat(),
        "windows": [1, 3, 7, 14],
        "models": {
            "anomaly_detection": "isolation_forest_model.pkl",
            "disease_classifier": "xgb_classifier.pkl",
        },
    }
    metadata_path = EXPORTS_DIR / "training_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved metadata to {metadata_path}")


def main():
    ensure_dirs()
    engine = create_engine(DATABASE_URL)

    # Load data
    X, y, groups, feature_cols = load_training_data(engine)

    # Train anomaly detection
    train_isolation_forest(X)

    # Train classifier
    train_xgboost_classifier(X, y, groups, feature_cols)

    # Save metadata
    save_training_metadata(feature_cols)

    print("\n✅ Training complete!")
    print(f"Models saved to {EXPORTS_DIR}")


if __name__ == "__main__":
    main()
