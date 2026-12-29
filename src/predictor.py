"""
Module for making predictions with the trained model
"""

import numpy as np
import pandas as pd
import joblib
import logging
from pathlib import Path
from typing import Dict, List, Union

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class Predictor:
    """Handles predictions with the trained model"""
    
    def __init__(self, model_path: str = None):
        project_dir = Path(__file__).resolve().parent.parent
        self.model_path = Path(model_path) if model_path else project_dir / "models" / "best_model.pkl"
        self.model_dir = self.model_path.parent
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.load_model()
        
    def load_model(self):
        """Load the trained model and artifacts"""
        try:
            self.model = joblib.load(self.model_path)
            self.scaler = joblib.load(self.model_dir / "scaler.pkl")
            self.feature_names = joblib.load(self.model_dir / "feature_names.pkl")
            logger.info(f"✅ Model loaded successfully from {self.model_path}")
            return True
        except Exception as e:
            logger.error(f"❌ Error loading model: {e}")
            return False
    
    def predict_single(self, features: Dict) -> Dict:
        """Make prediction for a single customer"""
        try:
            # Convert dict to array in correct order
            feature_values = [features.get(f, 0) for f in self.feature_names]
            feature_array = np.array(feature_values).reshape(1, -1)
            
            # Scale features
            feature_scaled = self.scaler.transform(feature_array)
            
            # Make prediction
            prediction = self.model.predict(feature_scaled)[0]
            probability = self.model.predict_proba(feature_scaled)[0][1]
            
            # Determine risk level
            if probability > 0.7:
                risk = "High Risk"
            elif probability > 0.4:
                risk = "Medium Risk"
            else:
                risk = "Low Risk"
            
            return {
                'prediction': int(prediction),
                'probability': float(probability),
                'risk_level': risk,
                'churn_prediction': 'Will Churn' if prediction == 1 else 'Will Stay'
            }
            
        except Exception as e:
            logger.error(f"❌ Prediction error: {e}")
            return {'error': str(e)}
    
    def predict_batch(self, features_list: List[Dict]) -> List[Dict]:
        """Make predictions for multiple customers"""
        results = []
        for features in features_list:
            result = self.predict_single(features)
            results.append(result)
        return results
    
    def predict_from_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Make predictions from a DataFrame"""
        try:
            # Ensure feature order
            X = df[self.feature_names].values
            
            # Scale features
            X_scaled = self.scaler.transform(X)
            
            # Make predictions
            predictions = self.model.predict(X_scaled)
            probabilities = self.model.predict_proba(X_scaled)[:, 1]
            
            # Add predictions to dataframe
            df_copy = df.copy()
            df_copy['churn_prediction'] = predictions
            df_copy['churn_probability'] = probabilities
            df_copy['risk_level'] = df_copy['churn_probability'].apply(
                lambda x: 'High Risk' if x > 0.7 else ('Medium Risk' if x > 0.4 else 'Low Risk')
            )
            
            return df_copy
            
        except Exception as e:
            logger.error(f"❌ Batch prediction error: {e}")
            return df