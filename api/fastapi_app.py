from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from db.repository import fetch_best_model, get_engine
from model.pipeline_utils import get_monitoring_state

# reuse preprocessing helpers
from model.preprocessing import build_feature_row_from_payload
from model.predict import LOOK_BACK, _load_local_model, _resolve_prediction_model

import mlflow
import joblib
import numpy as np
import pandas as pd


class PredictRequest(BaseModel):
    """Supports both batch-style (recent_hours, forecast_hours) and realtime feature-based requests.
    
    Batch-style (legacy):
    - district_id, recent_hours, forecast_hours 

    Realtime feature-based (new):
    - district_id, humidity, pressure, wind_speed, wind_direction, precipitation, cloudcover
    - recent_temps (list of recent temperature observations for lag features)
    """
    district_id: int | None = None
    recent_hours: int | None = None
    forecast_hours: int | None = None
    # realtime features
    humidity: float | None = None
    pressure: float | None = None
    wind_speed: float | None = None
    wind_direction: float | None = None
    precipitation: float | None = None
    cloudcover: float | None = None
    recent_temps: list[float] | None = None


app = FastAPI(title="Weather Inference API")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/champion/{district_id}")
def champion(district_id: int):
    row = fetch_best_model(int(district_id))
    if not row:
        raise HTTPException(status_code=404, detail="Champion not found for district")
    return row


@app.get("/drift-status/{district_id}")
def drift_status(district_id: int):
    monitoring = get_monitoring_state()
    key = f"district:{int(district_id)}"
    state = monitoring.get(key)
    if state is None:
        raise HTTPException(status_code=404, detail="No monitoring info for district")
    return state


@app.post("/predict")
def api_predict(req: PredictRequest):
    """Predict temperature for a district.
    
    Supports two modes:
    1. Batch/pipeline mode (legacy): send district_id, recent_hours, forecast_hours
    2. Realtime feature mode: send district_id + weather features (humidity, pressure, ..., recent_temps)
    
    Always uses the model with the lowest MAE (XGB vs LSTM).
    If no champion exists, automatically sets the best model as champion.
    """
    if req.district_id is None:
        raise HTTPException(status_code=400, detail="district_id is required")

    # Batch mode (legacy) - if recent_hours/forecast_hours provided
    if req.recent_hours is not None or req.forecast_hours is not None:
        from model.predict import predict
        try:
            output = predict(
                district_id=int(req.district_id),
                recent_hours=req.recent_hours or 72,
                forecast_hours=req.forecast_hours or 24
            )
            return {"mode": "batch", "result": output}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"batch prediction failed: {str(exc)}")

    # Realtime feature mode
    if req.humidity is None or req.pressure is None:
        raise HTTPException(
            status_code=400,
            detail=(
                "Provide either batch params (recent_hours, forecast_hours) "
                "or realtime features (humidity, pressure, wind_speed, wind_direction, precipitation, cloudcover, recent_temps)"
            ),
        )

    # Auto-select best model (and mark champion if none exists) for this district
    try:
        model_info = _resolve_prediction_model(int(req.district_id))
    except Exception as exc:
        raise HTTPException(
            status_code=404,
            detail=(
                f"No models found for district. "
                f"Train models first: 'python model/train_xgb.py && python model/train_lstm.py'. "
                f"Error: {str(exc)}"
            ),
        )
    best_model_name = model_info["model_name"]
    best_mae = model_info.get("mae")
    best_source = model_info.get("source")
    best_uri = model_info.get("uri")

    # Build features DataFrame from request body
    payload = req.dict()
    try:
        X = build_feature_row_from_payload(payload)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"feature preprocessing failed: {exc}")

    try:
        if best_model_name == "xgb":
            if best_source == "registry":
                m = mlflow.pyfunc.load_model(best_uri)
            else:
                m, _ = _load_local_model(int(req.district_id), "xgb")
            preds = m.predict(X)[0]
            return {
                "district_id": req.district_id,
                "model": "xgb",
                "mae": float(best_mae),
                "prediction": float(preds)
            }
        elif best_model_name == "lstm":
            # LSTM requires recent_temps series and scaler
            recent = payload.get("recent_temps")
            if not recent or len(recent) < 1:
                raise HTTPException(status_code=400, detail="LSTM model requires 'recent_temps' in payload")

            # load scaler and model artifacts
            if best_source == "registry":
                client = mlflow.tracking.MlflowClient()
                scaler_path = client.download_artifacts(model_info["version"].run_id, "scaler/scaler.pkl")
                scaler = joblib.load(scaler_path)
                lstm = mlflow.keras.load_model(best_uri)
            else:
                lstm, scaler = _load_local_model(int(req.district_id), "lstm")

            # prepare sequence of length LOOK_BACK
            seq = [float(x) for x in recent]
            if len(seq) < LOOK_BACK:
                seq = [seq[0]] * (LOOK_BACK - len(seq)) + seq
            data_scaled = scaler.transform(np.array(seq).reshape(-1, 1)).flatten().tolist()
            window = np.array(data_scaled[-LOOK_BACK:]).reshape(1, LOOK_BACK, 1)
            pred_scaled = float(lstm.predict(window, verbose=0)[0][0])
            predicted = float(scaler.inverse_transform(np.array([[pred_scaled]]))[0][0])
            return {
                "district_id": req.district_id,
                "model": "lstm",
                "mae": float(best_mae),
                "prediction": float(predicted)
            }
        else:
            raise HTTPException(status_code=500, detail=f"unsupported model: {best_model_name}")

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.fastapi_app:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")), reload=False)
