from typing import Annotated

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Riwaa readiness")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://tm-prod.dreamflow.cloud"],
    allow_methods=["POST"],
    allow_headers=["Content-Type"],
)

class Reading(BaseModel):
    day: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    temp: Annotated[float, Field(allow_inf_nan=False)]
    moisture: Annotated[float, Field(ge=0, le=100, allow_inf_nan=False)]
    ec: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    cn_initial: Annotated[float, Field(gt=0, allow_inf_nan=False)]


class Prediction(BaseModel):
    gi_pred: float
    days_left: float | None


@app.post("/predict", response_model=Prediction)
def predict_readiness(reading: Reading) -> Prediction:
    from riwa_inference import predict

    result = predict(**reading.model_dump())
    if result["days_left"] is None:
        raise HTTPException(status_code=503, detail="Days-left model unavailable")
    return Prediction.model_validate(result)
