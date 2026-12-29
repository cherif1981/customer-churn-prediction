"""
Module for data cleaning and preprocessing
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from typing import Tuple, List, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataCleaner:
    """Handles data cleaning, preprocessing, and encoding"""
    
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.numeric_cols = []
        self.categorical_cols = []
        
    def identify_column_types(self, df: pd.DataFrame, target_col: str = 'churn') -> Tuple[List[str], List[str]]:
        """Identify numeric and categorical columns"""
        self.numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_cols = df.select_dtypes(include=['object', 'string']).columns.tolist()
        
        # Remove customer_id from numeric if exists
        if 'customer_id' in self.numeric_cols:
            self.numeric_cols.remove('customer_id')
        if target_col in self.numeric_cols:
            self.numeric_cols.remove(target_col)
            
        logger.info(f"📊 Numeric columns: {len(self.numeric_cols)}")
        logger.info(f"📊 Categorical columns: {len(self.categorical_cols)}")
        
        return self.numeric_cols, self.categorical_cols
    
    def handle_missing_values(self, df: pd.DataFrame, strategy: str = 'median') -> pd.DataFrame:
        """Handle missing values in the dataset"""
        df_clean = df.copy()
        
        # Check for missing values
        missing = df_clean.isnull().sum()
        if missing.sum() > 0:
            logger.info(f"⚠️ Found {missing.sum()} missing values")
            
            # Numeric columns: fill with median or mean
            for col in self.numeric_cols:
                if col in df_clean.columns and df_clean[col].isnull().sum() > 0:
                    if strategy == 'median':
                        fill_value = df_clean[col].median()
                    elif strategy == 'mean':
                        fill_value = df_clean[col].mean()
                    else:
                        mode_values = df_clean[col].mode()
                        fill_value = mode_values.iloc[0] if not mode_values.empty else 0
                    if pd.isna(fill_value):
                        fill_value = 0
                    
                    df_clean[col] = df_clean[col].fillna(fill_value)
                    logger.info(f"  Filled {col} with {strategy}: {fill_value:.2f}")
            
            # Categorical columns: fill with mode
            for col in self.categorical_cols:
                if col in df_clean.columns and df_clean[col].isnull().sum() > 0:
                    mode_values = df_clean[col].mode()
                    mode_val = mode_values.iloc[0] if not mode_values.empty else "Unknown"
                    df_clean[col] = df_clean[col].fillna(mode_val)
                    logger.info(f"  Filled {col} with mode: {mode_val}")
        
        return df_clean
    
    def handle_outliers(self, df: pd.DataFrame, method: str = 'iqr', threshold: float = 1.5) -> pd.DataFrame:
        """Handle outliers using IQR or Z-score method"""
        df_clean = df.copy()
        
        if method == 'iqr':
            for col in self.numeric_cols:
                if col in df_clean.columns:
                    Q1 = df_clean[col].quantile(0.25)
                    Q3 = df_clean[col].quantile(0.75)
                    IQR = Q3 - Q1
                    lower_bound = Q1 - threshold * IQR
                    upper_bound = Q3 + threshold * IQR
                    
                    outliers = ((df_clean[col] < lower_bound) | (df_clean[col] > upper_bound)).sum()
                    if outliers > 0:
                        # Cap outliers instead of removing
                        df_clean[col] = df_clean[col].clip(lower=lower_bound, upper=upper_bound)
                        logger.info(f"  Capped {outliers} outliers in {col}")
        
        elif method == 'zscore':
            from scipy import stats
            for col in self.numeric_cols:
                if col in df_clean.columns:
                    values = df_clean[col].dropna()
                    if values.empty:
                        continue
                    z_scores = np.abs(stats.zscore(values))
                    outliers = int((z_scores > threshold).sum())
                    if outliers > 0:
                        # Winsorize outliers
                        df_clean[col] = df_clean[col].clip(lower=df_clean[col].quantile(0.01),
                                                           upper=df_clean[col].quantile(0.99))
                        logger.info(f"  Winsorized {outliers} outliers in {col}")
        
        return df_clean
    
    def encode_categorical(self, df: pd.DataFrame, method: str = 'label') -> pd.DataFrame:
        """Encode categorical variables"""
        df_encoded = df.copy()
        
        if method == 'label':
            for col in self.categorical_cols:
                if col in df_encoded.columns and col not in ['customer_id']:
                    le = LabelEncoder()
                    df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
                    self.label_encoders[col] = le
                    logger.info(f"  Encoded {col} with LabelEncoder")
        
        elif method == 'onehot':
            df_encoded = pd.get_dummies(df_encoded, columns=self.categorical_cols, drop_first=True)
            logger.info(f"  One-hot encoded categorical columns")
        
        return df_encoded
    
    def scale_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Scale numeric features"""
        df_scaled = df.copy()
        
        # Get numeric columns (excluding target and ID)
        numeric_cols = [col for col in self.numeric_cols if col in df_scaled.columns]
        
        if fit:
            df_scaled[numeric_cols] = self.scaler.fit_transform(df_scaled[numeric_cols])
            logger.info(f"✅ Scaled {len(numeric_cols)} numeric features")
        else:
            df_scaled[numeric_cols] = self.scaler.transform(df_scaled[numeric_cols])
        
        return df_scaled
    
    def clean_data(self, df: pd.DataFrame, target_col: str = 'churn', 
                   scale: bool = True, encode: bool = True) -> pd.DataFrame:
        """Complete data cleaning pipeline"""
        logger.info("🔄 Starting data cleaning pipeline...")
        
        # Identify column types
        self.identify_column_types(df, target_col)
        
        # Handle missing values
        df = self.handle_missing_values(df)
        
        # Handle outliers
        df = self.handle_outliers(df)
        
        # Encode categorical variables
        if encode:
            df = self.encode_categorical(df)
        
        # Scale features
        if scale:
            df = self.scale_features(df)
        
        logger.info("✅ Data cleaning complete")
        return df
    
    def save_encoders(self, path: str = 'models/'):
        """Save label encoders and scaler"""
        import joblib
        joblib.dump(self.label_encoders, f'{path}/label_encoders.pkl')
        joblib.dump(self.scaler, f'{path}/scaler.pkl')
        logger.info(f"✅ Saved encoders to {path}")