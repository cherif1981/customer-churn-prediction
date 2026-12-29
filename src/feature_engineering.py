"""
Module for feature engineering and creation
"""

import pandas as pd
import numpy as np
from typing import List, Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FeatureEngineer:
    """Handles feature engineering and creation"""
    
    def __init__(self):
        self.created_features = []
        
    def create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create interaction features between important variables"""
        df_fe = df.copy()
        
        # Age and tenure interaction
        if 'age' in df.columns and 'tenure' in df.columns:
            df_fe['age_tenure_ratio'] = df['age'] / (df['tenure'] + 1)
            self.created_features.append('age_tenure_ratio')
        
        # Monthly charges and tenure interaction
        if 'monthly_charges' in df.columns and 'tenure' in df.columns:
            df_fe['charges_per_month_tenure'] = df['monthly_charges'] / (df['tenure'] + 1)
            self.created_features.append('charges_per_month_tenure')
        if 'total_charges' in df.columns and 'tenure' in df.columns:
            df_fe['total_charges_per_month'] = df['total_charges'] / (df['tenure'] + 1)
            self.created_features.append('total_charges_per_month')
        
        # Payment delay and support calls interaction
        if 'payment_delay' in df.columns and 'support_calls' in df.columns:
            df_fe['customer_satisfaction_score'] = 10 - (df['payment_delay'] + df['support_calls'] * 2)
            df_fe['customer_satisfaction_score'] = df_fe['customer_satisfaction_score'].clip(0, 10)
            self.created_features.append('customer_satisfaction_score')
        
        logger.info(f"✅ Created {len(self.created_features)} interaction features")
        return df_fe
    
    def create_aggregate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create aggregate features - numeric only"""
        df_fe = df.copy()
        
        # Tenure categories (numeric)
        if 'tenure' in df.columns:
            df_fe['tenure_group'] = pd.cut(df['tenure'], 
                                          bins=[-1, 6, 12, 24, 48, 72], 
                                          labels=[0, 1, 2, 3, 4])  # Numeric labels
            df_fe['tenure_group'] = df_fe['tenure_group'].astype(int)
            self.created_features.append('tenure_group')
        
        # Age groups (numeric)
        if 'age' in df.columns:
            df_fe['age_group'] = pd.cut(df['age'], 
                                       bins=[17, 30, 40, 50, 60, 70], 
                                       labels=[0, 1, 2, 3, 4])  # Numeric labels
            df_fe['age_group'] = df_fe['age_group'].astype(int)
            self.created_features.append('age_group')
        
        # Monthly charges categories (numeric)
        if 'monthly_charges' in df.columns:
            df_fe['charges_group'] = pd.cut(df['monthly_charges'], 
                                           bins=[-1, 30, 60, 90, 120], 
                                           labels=[0, 1, 2, 3])  # Numeric labels
            df_fe['charges_group'] = df_fe['charges_group'].astype(int)
            self.created_features.append('charges_group')
        
        logger.info(f"✅ Created {len(self.created_features)} aggregate features")
        return df_fe
    
    def create_risk_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create risk score features"""
        df_fe = df.copy()
        
        # Initialize risk score
        df_fe['churn_risk_score'] = 0
        
        # Contract type risk (if exists and is numeric)
        if 'contract_type' in df.columns:
            if df['contract_type'].dtype == 'object':
                contract_risk = {
                    'Month-to-month': 3,
                    'One year': 2,
                    'Two year': 1
                }
                df_fe['contract_risk'] = df['contract_type'].map(contract_risk).fillna(2)
                df_fe['churn_risk_score'] += df_fe['contract_risk']
                self.created_features.append('contract_risk')
            else:
                # If already numeric, use it directly
                df_fe['contract_risk'] = df['contract_type']
                self.created_features.append('contract_risk')
        
        # Payment method risk
        if 'payment_method' in df.columns:
            if df['payment_method'].dtype == 'object':
                payment_risk = {
                    'Electronic check': 3,
                    'Mailed check': 2,
                    'Bank transfer': 1,
                    'Credit card': 1
                }
                df_fe['payment_risk'] = df['payment_method'].map(payment_risk).fillna(2)
                df_fe['churn_risk_score'] += df_fe['payment_risk']
                self.created_features.append('payment_risk')
        
        # Tenure risk (inverse)
        if 'tenure' in df.columns:
            df_fe['tenure_risk'] = -df['tenure'] / 24
            df_fe['churn_risk_score'] += df_fe['tenure_risk']
            self.created_features.append('tenure_risk')
        
        # Support calls risk
        if 'support_calls' in df.columns:
            df_fe['support_risk'] = df['support_calls'] * 2
            df_fe['churn_risk_score'] += df_fe['support_risk']
            self.created_features.append('support_risk')
        
        # Normalize risk score to 0-10
        df_fe['churn_risk_score'] = df_fe['churn_risk_score'].clip(0, 10)
        
        logger.info(f"✅ Created risk features")
        return df_fe
    
    def select_features(self, df: pd.DataFrame, target_col: str = 'churn', 
                       correlation_threshold: float = 0.9) -> pd.DataFrame:
        """Select important features and remove highly correlated ones"""
        df_selected = df.copy()
        
        # Remove customer_id if exists
        if 'customer_id' in df_selected.columns:
            df_selected.drop('customer_id', axis=1, inplace=True)
        
        # Remove any remaining object/string columns
        object_cols = df_selected.select_dtypes(include=['object']).columns.tolist()
        if object_cols:
            logger.warning(f"⚠️ Dropping object columns: {object_cols}")
            df_selected = df_selected.drop(columns=object_cols)
        
        # Separate target
        X = df_selected.drop(target_col, axis=1) if target_col in df_selected.columns else df_selected
        y = df_selected[target_col] if target_col in df_selected.columns else None
        
        # Check correlation
        if len(X.columns) > 1:
            # Ensure all columns are numeric
            for col in X.columns:
                if not pd.api.types.is_numeric_dtype(X[col]):
                    logger.warning(f"⚠️ Converting {col} to numeric")
                    X[col] = pd.to_numeric(X[col], errors='coerce').fillna(0)
            
            corr_matrix = X.corr().abs()
            upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
            
            to_drop = [column for column in upper_tri.columns if any(upper_tri[column] > correlation_threshold)]
            
            if to_drop:
                logger.info(f"  Dropping {len(to_drop)} highly correlated features")
                X = X.drop(columns=to_drop)
                self.created_features = [f for f in self.created_features if f not in to_drop]
        
        # Combine back
        if target_col in df_selected.columns:
            df_selected = pd.concat([X, df_selected[target_col]], axis=1)
        else:
            df_selected = X
        
        logger.info(f"✅ Selected {len(X.columns)} numeric features for modeling")
        logger.info(f"📊 Features: {X.columns.tolist()}")
        
        return df_selected
    
    def engineer_features(self, df: pd.DataFrame, target_col: str = 'churn') -> pd.DataFrame:
        """Complete feature engineering pipeline"""
        logger.info("🔄 Starting feature engineering pipeline...")
        
        # Create all features
        df = self.create_interaction_features(df)
        df = self.create_aggregate_features(df)
        df = self.create_risk_features(df)
        
        # Select best features (this will remove object columns)
        df = self.select_features(df, target_col)
        
        logger.info(f"✅ Feature engineering complete. Total features: {len(df.columns)}")
        return df