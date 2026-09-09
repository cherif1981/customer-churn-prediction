"""
Simple FastAPI for churn prediction
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
import os
from typing import Dict, List

app = FastAPI(title="Customer Churn Prediction API")

# Load model and artifacts
try:
    model = joblib.load('models/best_model.pkl')
    feature_names = joblib.load('models/feature_names.pkl')
    scaler = joblib.load('models/scaler.pkl')
    print("✅ Model loaded successfully")
except:
    model = None
    feature_names = []
    print("❌ Model not found. Run main_final.py first.")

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
    
    try:
        # Prepare features in correct order
        feature_values = [request.features.get(f, 0) for f in feature_names]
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