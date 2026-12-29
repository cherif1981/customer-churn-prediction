import pandas as pd

from src.data_cleaner import DataCleaner


def test_clean_data_does_not_scale_target():
    df = pd.DataFrame({
        "customer_id": [1, 2, 3],
        "age": [20, 40, 60],
        "contract": ["Month", "Year", "Year"],
        "churn": [0, 1, 0],
    })

    cleaner = DataCleaner()
    result = cleaner.clean_data(df, target_col="churn")

    assert set(result["churn"]) == {0, 1}
