"""
Module for comprehensive model evaluation and visualization
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve, average_precision_score, accuracy_score,
    precision_score, recall_score, f1_score, roc_auc_score
)
import shap
import logging
from typing import Dict, Tuple, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelEvaluator:
    """Comprehensive model evaluation with visualizations"""
    
    def __init__(self, model, feature_names: list):
        self.model = model
        self.feature_names = feature_names
        self.metrics = {}
        self.confusion_matrix = None
        self.classification_report = None
        self.y_test = None
        self.y_pred = None
        self.y_pred_proba = None
        
    def evaluate_model(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """Evaluate model on test set"""
        logger.info("🔄 Evaluating model on test set...")
        
        # Predictions
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        self.metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_pred_proba),
            'average_precision': average_precision_score(y_test, y_pred_proba)
        }
        
        logger.info("✅ Test set metrics:")
        for metric, value in self.metrics.items():
            logger.info(f"  {metric}: {value:.4f}")
        
        # Additional metrics
        self.confusion_matrix = confusion_matrix(y_test, y_pred)
        self.classification_report = classification_report(y_test, y_pred)
        self.y_test = y_test
        self.y_pred = y_pred
        self.y_pred_proba = y_pred_proba
        
        return self.metrics
    
    def plot_confusion_matrix(self, save_path: Optional[str] = None):
        """Plot confusion matrix"""
        if self.confusion_matrix is None:
            logger.error("❌ Run evaluate_model() first")
            return
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(self.confusion_matrix, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Not Churn', 'Churn'],
                    yticklabels=['Not Churn', 'Churn'])
        plt.title('Confusion Matrix')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        
        if save_path:
            plt.savefig(save_path)
            logger.info(f"✅ Confusion matrix saved to {save_path}")
        plt.show()
    
    def plot_roc_curve(self, save_path: Optional[str] = None):
        """Plot ROC curve"""
        if self.y_test is None or self.y_pred_proba is None:
            logger.error("❌ Run evaluate_model() first")
            return
        
        fpr, tpr, _ = roc_curve(self.y_test, self.y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path)
            logger.info(f"✅ ROC curve saved to {save_path}")
        plt.show()
    
    def plot_precision_recall_curve(self, save_path: Optional[str] = None):
        """Plot Precision-Recall curve"""
        if self.y_test is None or self.y_pred_proba is None:
            logger.error("❌ Run evaluate_model() first")
            return
        
        precision, recall, _ = precision_recall_curve(self.y_test, self.y_pred_proba)
        avg_precision = average_precision_score(self.y_test, self.y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='blue', lw=2,
                label=f'PR curve (AP = {avg_precision:.2f})')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.legend(loc="lower left")
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path)
            logger.info(f"✅ PR curve saved to {save_path}")
        plt.show()
    
    def plot_feature_importance(self, top_n: int = 20, save_path: Optional[str] = None):
        """Plot feature importance"""
        try:
            if hasattr(self.model, 'feature_importances_'):
                importance = self.model.feature_importances_
            elif hasattr(self.model, 'coef_'):
                importance = np.abs(self.model.coef_[0])
            else:
                logger.warning("⚠️ Model doesn't support feature importance")
                return
            
            # Create DataFrame
            feature_importance = pd.DataFrame({
                'feature': self.feature_names[:len(importance)],
                'importance': importance
            }).sort_values('importance', ascending=False)
            
            # Plot top N features
            plt.figure(figsize=(10, 8))
            top_features = feature_importance.head(top_n)
            plt.barh(top_features['feature'], top_features['importance'])
            plt.xlabel('Importance')
            plt.title(f'Top {top_n} Feature Importance')
            plt.gca().invert_yaxis()
            
            if save_path:
                plt.savefig(save_path)
                logger.info(f"✅ Feature importance saved to {save_path}")
            plt.show()
            
            return feature_importance
            
        except Exception as e:
            logger.error(f"❌ Error plotting feature importance: {e}")
            return None
    
    def plot_shap_values(self, X_sample: np.ndarray, save_path: Optional[str] = None):
        """Plot SHAP values for model interpretation"""
        try:
            # Create explainer
            explainer = shap.TreeExplainer(self.model)
            shap_values = explainer.shap_values(X_sample)
            
            # Summary plot
            plt.figure(figsize=(12, 8))
            shap.summary_plot(shap_values, X_sample, feature_names=self.feature_names, show=False)
            
            if save_path:
                plt.savefig(save_path)
                logger.info(f"✅ SHAP plot saved to {save_path}")
            plt.show()
            
        except Exception as e:
            logger.error(f"❌ Error plotting SHAP values: {e}")
    
    def plot_all_curves(self, save_dir: str = 'plots/'):
        """Plot all evaluation curves"""
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        self.plot_confusion_matrix(f'{save_dir}/confusion_matrix.png')
        self.plot_roc_curve(f'{save_dir}/roc_curve.png')
        self.plot_precision_recall_curve(f'{save_dir}/precision_recall_curve.png')
        self.plot_feature_importance(save_path=f'{save_dir}/feature_importance.png')
        
        logger.info(f"✅ All plots saved to {save_dir}/")
    
    def get_classification_report(self) -> str:
        """Get classification report"""
        if self.classification_report is None:
            logger.error("❌ Run evaluate_model() first")
            return ""
        
        logger.info("\n📊 Classification Report:")
        print(self.classification_report)
        return self.classification_report
    
    def get_metrics_df(self) -> pd.DataFrame:
        """Get metrics as DataFrame"""
        return pd.DataFrame([self.metrics])
    
    def save_metrics(self, filepath: str = 'models/metrics.csv'):
        """Save metrics to CSV"""
        metrics_df = self.get_metrics_df()
        metrics_df.to_csv(filepath, index=False)
        logger.info(f"✅ Metrics saved to {filepath}")