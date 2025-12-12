"""Train and save a tiny XGBoost model (Booster) and export as a list
so `prediction_service` can load it as an ensemble.

Usage:
    python ml/models/make_dummy_model.py
This creates `ml/models/xgb_disease_v1.pkl` containing a list with one Booster.
"""
import os
import numpy as np
import xgboost as xgb
import joblib
from pathlib import Path


def make_and_save(path: str = "ml/models/xgb_disease_v1.pkl"):
    Path(Path(path).parent).mkdir(parents=True, exist_ok=True)
    # create tiny synthetic dataset: 100 rows, 6 features
    rng = np.random.RandomState(42)
    X = rng.normal(size=(200, 6))
    # create a target that is a smooth function
    y = (X[:, 0] * 0.3 + X[:, 1] * -0.2 + rng.normal(scale=0.1, size=200)).astype(float)

    dtrain = xgb.DMatrix(X, label=y)
    params = {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "seed": 42,
    }
    bst = xgb.train(params, dtrain, num_boost_round=20)
    # save as a list of boosters (ensemble)
    models = [bst]
    joblib.dump(models, path)
    print(f"Saved dummy model to {path}")


if __name__ == "__main__":
    make_and_save()
