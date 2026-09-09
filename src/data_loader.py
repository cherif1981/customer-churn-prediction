"""
Module for loading and initial data validation
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
from typing import Tuple, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataLoader:
    """Handles data loading and initial validation"""
    
    def __init__(self, data_path: str):
        self.data_path = Path(data_path)
        self.df = None
        
    def load_data(self) -> pd.DataFrame:
        """Load data from CSV file"""
        try:
            if not self.data_path.exists():
                raise FileNotFoundError(f"Data file not found: {self.data_path}")
            
            self.df = pd.read_csv(self.data_path)
            logger.info(f"✅ Data loaded successfully. Shape: {self.df.shape}")
            logger.info(f"📊 Columns: {self.df.columns.tolist()}")
            
            return self.df
            
        except Exception as e:
            logger.error(f"❌ Error loading data: {e}")
            raise
    
    def get_basic_info(self) -> dict:
        """Get basic information about the dataset"""
        if self.df is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        info = {
            'shape': self.df.shape,
            'columns': self.df.columns.tolist(),
            'dtypes': self.df.dtypes.to_dict(),
            'missing_values': self.df.isnull().sum().to_dict(),
            'missing_percentage': (self.df.isnull().sum() / len(self.df) * 100).to_dict(),
            'duplicates': self.df.duplicated().sum(),
            'memory_usage': self.df.memory_usage(deep=True).sum() / 1024**2  # MB
        }
        
        logger.info(f"📊 Dataset Info:")
        for key, value in info.items():
            if key not in ['columns', 'dtypes']:
                logger.info(f"  {key}: {value}")
        
        return info
    
    def create_sample_data(self, n_samples: int = 10000) -> pd.DataFrame:
        """Create synthetic customer data for demonstration"""
        np.random.seed(42)
        
        data = {
            'customer_id': range(1, n_samples + 1),
            'age': np.random.randint(18, 70, n_samples),
            'gender': np.random.choice(['Male', 'Female'], n_samples),
            'tenure': np.random.randint(0, 72, n_samples),
            'monthly_charges': np.round(np.random.uniform(20, 120, n_samples), 2),
            'total_charges': np.round(np.random.uniform(100, 8000, n_samples), 2),
            'contract_type': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples, 
                                             p=[0.5, 0.3, 0.2]),
            'payment_method': np.random.choice(['Electronic check', 'Mailed check', 'Bank transfer', 'Credit card'], 
                                              n_samples),
            'paperless_billing': np.random.choice(['Yes', 'No'], n_samples),
            'online_security': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'online_backup': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'device_protection': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'tech_support': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'streaming_tv': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'streaming_movies': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'internet_service': np.random.choice(['DSL', 'Fiber optic', 'No'], n_samples, p=[0.4, 0.4, 0.2]),
            'num_services': np.random.randint(1, 8, n_samples),
            'avg_monthly_usage': np.random.uniform(0, 1000, n_samples),
            'support_calls': np.random.poisson(2, n_samples),
            'payment_delay': np.random.poisson(1, n_samples),
            'churn': np.random.choice([0, 1], n_samples, p=[0.75, 0.25])  # 25% churn rate
        }
        
        df = pd.DataFrame(data)
        
        # Add some correlations to make it realistic
        # Higher support calls -> higher churn
        df.loc[df['support_calls'] > 5, 'churn'] = np.random.choice([0, 1], 
                                                                   size=len(df[df['support_calls'] > 5]), 
                                                                   p=[0.3, 0.7])
        
        # Month-to-month contracts have higher churn
        mask = df['contract_type'] == 'Month-to-month'
        df.loc[mask, 'churn'] = np.random.choice([0, 1], size=len(df[mask]), p=[0.4, 0.6])
        
        # Longer tenure -> lower churn
        df.loc[df['tenure'] > 24, 'churn'] = np.random.choice([0, 1], 
                                                             size=len(df[df['tenure'] > 24]), 
                                                             p=[0.9, 0.1])
        
        # Save the data
        self.data_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(self.data_path, index=False)
        logger.info(f"✅ Created sample data with {n_samples} rows")
        
        return df