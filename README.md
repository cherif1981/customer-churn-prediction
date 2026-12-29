# Customer Churn Prediction

End-to-end machine learning system for customer churn prediction.

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
uvicorn src.api:app --reload
```

The training pipeline creates a synthetic dataset, trains Logistic Regression and
Random Forest models, selects the model with the highest ROC-AUC, and saves the
artifacts under `models/`.

## Problem

## Dataset

## Business Objective

## Architecture

## Data Pipeline

## Feature Engineering

## Models

- Logistic Regression
- Random Forest
- XGBoost

## Model Comparison

| Model | Precision | Recall | F1 | ROC-AUC |
|------|-----------|--------|----|---------|

## Explainability

SHAP

## API

POST /predict

## Docker

## Testing

## CI/CD

## Deployment

## Future Improvements