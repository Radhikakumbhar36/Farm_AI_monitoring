import joblib
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score


def load_training_data(engine):
    # Placeholder: load feature snapshots and labeled outcomes joined
    q = "SELECT fs.feature_json, lo.disease_code, lo.onset_date, fs.cattle_id, fs.snapshot_date FROM feature_snapshot fs JOIN labeled_outcomes lo ON fs.cattle_id = lo.cattle_id"
    df = pd.read_sql(q, engine, parse_dates=["snapshot_date", "onset_date"])
    # expand feature_json
    feats = pd.json_normalize(df["feature_json"])
    feats.index = df.index
    X = feats
    y = (df["onset_date"] - df["snapshot_date"]).dt.days <= 7
    groups = df["cattle_id"]
    return X, y.astype(int), groups


def train_xgb(engine, model_path="ml/models/xgb_disease_v1.pkl"):
    X, y, groups = load_training_data(engine)
    params = {"objective": "binary:logistic", "eval_metric": "auc", "verbosity": 1}
    gkf = GroupKFold(n_splits=5)
    models = []
    scores = []
    for train_idx, val_idx in gkf.split(X, y, groups):
        dtrain = xgb.DMatrix(X.iloc[train_idx], label=y.iloc[train_idx])
        dval = xgb.DMatrix(X.iloc[val_idx], label=y.iloc[val_idx])
        bst = xgb.train(params, dtrain, num_boost_round=500, evals=[(dval, "val")], early_stopping_rounds=25)
        preds = bst.predict(dval)
        auc = roc_auc_score(y.iloc[val_idx], preds)
        scores.append(auc)
        models.append(bst)
    joblib.dump(models, model_path)
    print("Trained models, cv scores:", scores)
    return models


if __name__ == "__main__":
    from sqlalchemy import create_engine
    from backend.app.config import DATABASE_URL

    engine = create_engine(DATABASE_URL)
    train_xgb(engine)
