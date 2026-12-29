"""
Simple FastAPI for churn prediction
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
from pathlib import Path
from typing import Dict

app = FastAPI(title="Customer Churn Prediction API")

# Load model artifacts relative to the package so the API works from any cwd.
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
try:
    model = joblib.load(MODEL_DIR / "best_model.pkl")
    feature_names = joblib.load(MODEL_DIR / "feature_names.pkl")
    scaler = joblib.load(MODEL_DIR / "scaler.pkl")
except (FileNotFoundError, OSError, EOFError):
    model = None
    feature_names = []
    scaler = None
    print("❌ Model not found. Run main.py first.")

class PredictionRequest(BaseModel):
    features: Dict[str, float]

class PredictionResponse(BaseModel):
    prediction: int
    probability: float
    churn_prediction: str

@app.get("/")
async def root():
    return {
        "message": "Customer Churn Prediction API",
        "status": "running",
        "model_loaded": model is not None
    }

@app.get("/features")
async def get_features():
    return {"features": feature_names, "count": len(feature_names)}

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    missing = [name for name in feature_names if name not in request.features]
    if missing:
        raise HTTPException(
            status_code=422,
            detail=f"Missing required features: {', '.join(missing)}",
        )

    try:
        # Prepare features in correct order
        feature_values = [float(request.features[f]) for f in feature_names]
        feature_array = np.array(feature_values).reshape(1, -1)
        
        # Scale features
        feature_scaled = scaler.transform(feature_array)
        
        # Predict
        prediction = int(model.predict(feature_scaled)[0])
        probability = float(model.predict_proba(feature_scaled)[0][1])
        
        return PredictionResponse(
            prediction=prediction,
            probability=probability,
            churn_prediction="Will Churn" if prediction == 1 else "Will Stay"
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)