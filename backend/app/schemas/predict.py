from pydantic import BaseModel
from typing import Optional, List
from datetime import date


class PredictRequest(BaseModel):
    cattle_id: int
    snapshot_date: Optional[date] = None
    horizon_days: int = 3


class ShapItem(BaseModel):
    feature: str
    value: float


class PredictResponse(BaseModel):
    cattle_id: int
    model: str
    prediction_date: str
    horizon_days: int
    probabilities: List[dict]
    top_shap: Optional[List[ShapItem]] = None
