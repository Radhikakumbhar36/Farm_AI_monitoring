from fastapi import APIRouter, HTTPException
from ..schemas.predict import PredictRequest, PredictResponse
from ..services.prediction_service import predict_for_snapshot

router = APIRouter()


@router.post("/", response_model=PredictResponse)
def predict(req: PredictRequest):
    # snapshot_date can be None -> service will select latest snapshot
    res = predict_for_snapshot(req.cattle_id, req.snapshot_date, req.horizon_days)
    if res.get("error"):
        raise HTTPException(status_code=404, detail=res.get("error"))
    return PredictResponse(
        cattle_id=req.cattle_id,
        model="xgb_disease_v1",
        prediction_date="",
        horizon_days=req.horizon_days,
        probabilities=[{"disease_code": "unknown", "prob": res.get("prob")}],
        top_shap=None,
    )
