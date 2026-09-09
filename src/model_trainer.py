"""
Module for model training (Windows compatible - No Parallel Processing)
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import mlflow
import mlflow.sklearn
import joblib
import logging
from typing import Dict, Any

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelTrainer:
    """Handles model training with hyperparameter tuning"""
    
    def __init__(self, model_dir: str = 'models'):
        self.model_dir = model_dir
        self.best_model = None
        self.best_params = None
        self.best_score = 0
        self.models = {}
        self.results = {}
        
    def get_models(self) -> Dict[str, Any]:
        """Define models - Simple models for Windows compatibility"""
        models = {
            'logistic_regression': {
                'model': LogisticRegression(random_state=42, max_iter=1000),
                'params': {
                    'C': [0.01, 0.1, 1.0, 10.0],
                    'penalty': ['l2'],
                    'solver': ['lbfgs', 'liblinear'],
                    'class_weight': ['balanced', None]
                }
            },
            'random_forest': {
                'model': RandomForestClassifier(random_state=42, n_jobs=1),  # n_jobs=1 to avoid parallel issues
                'params': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [10, 20, 30, None],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4],
                    'class_weight': ['balanced', 'balanced_subsample', None]
                }
            },
            'gradient_boosting': {
                'model': GradientBoostingClassifier(random_state=42),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'learning_rate': [0.01, 0.05, 0.1],
                    'max_depth': [3, 5, 7],
                    'min_samples_split': [2, 5, 10],
                    'subsample': [0.8, 0.9, 1.0]
                }
            }
        }
        return models
    
    def train_models(self, X_train, y_train, X_val, y_val, cv_folds=3, n_iter=10):
        """Train multiple models with hyperparameter tuning (No parallel)"""
        
        logger.info("🔄 Starting model training...")
        logger.info("ℹ️ Using Logistic Regression, Random Forest, and Gradient Boosting")
        
        # Set MLflow experiment
        mlflow.set_experiment("Customer_Churn_Prediction")
        
        self.models = self.get_models()
        
        for model_name, config in self.models.items():
            logger.info(f"\n{'='*50}")
            logger.info(f"Training: {model_name}")
            logger.info(f"{'='*50}")
            
            with mlflow.start_run(run_name=model_name) as run:
                # Perform hyperparameter search (NO parallel processing)
                cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
                
                random_search = RandomizedSearchCV(
                    config['model'],
                    config['params'],
                    n_iter=n_iter,
                    cv=cv,
                    scoring='roc_auc',
                    random_state=42,
                    n_jobs=1,  # IMPORTANT: No parallel processing
                    verbose=0
                )
                
                logger.info(f"  Running {n_iter} iterations with {cv_folds}-fold CV...")
                random_search.fit(X_train, y_train)
                
                # Get best model
                best_model = random_search.best_estimator_
                best_params = random_search.best_params_
                cv_score = random_search.best_score_
                
                # Validate on validation set
                y_pred = best_model.predict(X_val)
                y_pred_proba = best_model.predict_proba(X_val)[:, 1]
                
                # Calculate metrics
                metrics = {
                    'accuracy': accuracy_score(y_val, y_pred),
                    'precision': precision_score(y_val, y_pred),
                    'recall': recall_score(y_val, y_pred),
                    'f1': f1_score(y_val, y_pred),
                    'roc_auc': roc_auc_score(y_val, y_pred_proba)
                }
                
                # Log to MLflow
                mlflow.log_params(best_params)
                for metric_name, value in metrics.items():
                    mlflow.log_metric(f'val_{metric_name}', value)
                mlflow.log_metric('cv_roc_auc', cv_score)
                
                # Log model
                mlflow.sklearn.log_model(best_model, model_name)
                
                # Store results
                self.results[model_name] = {
                    'best_params': best_params,
                    'cv_score': cv_score,
                    'metrics': metrics,
                    'model': best_model,
                    'run_id': run.info.run_id
                }
                
                logger.info(f"✅ {model_name} completed:")
                logger.info(f"  CV ROC-AUC: {cv_score:.4f}")
                logger.info(f"  Validation ROC-AUC: {metrics['roc_auc']:.4f}")
                logger.info(f"  Validation F1: {metrics['f1']:.4f}")
                
                # Track best model
                if metrics['roc_auc'] > self.best_score:
                    self.best_score = metrics['roc_auc']
                    self.best_model = best_model
                    self.best_params = best_params
                    self.best_model_name = model_name
        
        # Save best model
        self.save_best_model()
        
        logger.info(f"\n{'='*50}")
        logger.info(f"🏆 Best Model: {self.best_model_name}")
        logger.info(f"  ROC-AUC: {self.best_score:.4f}")
        logger.info(f"{'='*50}")
        
        return self.results
    
    def save_best_model(self):
        """Save the best model"""
        import os
        os.makedirs(self.model_dir, exist_ok=True)
        
        joblib.dump(self.best_model, f'{self.model_dir}/best_model.pkl')
        joblib.dump(self.best_params, f'{self.model_dir}/best_params.pkl')
        
        logger.info(f"✅ Saved best model to {self.model_dir}/")
    
    def load_best_model(self):
        """Load the best model"""
        try:
            self.best_model = joblib.load(f'{self.model_dir}/best_model.pkl')
            logger.info(f"✅ Loaded best model from {self.model_dir}/")
            return self.best_model
        except Exception as e:
            logger.error(f"❌ Error loading model: {e}")
            return None