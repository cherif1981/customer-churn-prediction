import pandas as pd

from src.feature_engineering import FeatureEngineer


def test_feature_engineering_handles_missing_optional_columns():
    df = pd.DataFrame({
        "tenure": [1, 12, 30],
        "monthly_charges": [50.0, 80.0, 110.0],
        "churn": [1, 0, 1],
    })

    result = FeatureEngineer().engineer_features(df)

    assert "total_charges_per_month" not in result.columns
    assert "churn" in result.columns

