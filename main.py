"""
Final working version - Customer Churn Prediction
لا يحتاج إلى أي مكتبات إضافية - يعمل على جميع إصدارات Python
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib
import os
import warnings
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')

print("="*60)
print("🚀 Customer Churn Prediction - Final Version")
print("="*60)

# 1. Create sample data (بدون أي قيم فارغة)
print("\n📊 Creating sample data...")
np.random.seed(42)
n = 2000

# إنشاء بيانات نظيفة تماماً
data = {
    'tenure': np.random.randint(0, 72, n),
    'monthly_charges': np.round(np.random.uniform(20, 120, n), 2),
    'total_charges': np.round(np.random.uniform(100, 8000, n), 2),
    'num_services': np.random.randint(1, 8, n),
    'support_calls': np.random.poisson(2, n),
    'payment_delay': np.random.poisson(1, n),
    'age': np.random.randint(18, 70, n),
}

df = pd.DataFrame(data)

# إنشاء target (churn) بناءً على قواعد بسيطة
df['churn'] = 0
df.loc[df['support_calls'] > 4, 'churn'] = 1
df.loc[df['tenure'] < 6, 'churn'] = np.random.choice([0,1], size=len(df[df['tenure'] < 6]), p=[0.3,0.7])
df.loc[df['monthly_charges'] > 100, 'churn'] = np.random.choice([0,1], size=len(df[df['monthly_charges'] > 100]), p=[0.4,0.6])

print(f"✅ Data created: {df.shape}")
print(f"✅ Churn rate: {df['churn'].mean():.2%}")
print(f"✅ No missing values: {df.isnull().sum().sum() == 0}")

# 2. Prepare features
print("\n🔧 Preparing features...")
X = df.drop('churn', axis=1)
y = df['churn']

# التأكد من أن جميع الأعمدة رقمية
for col in X.columns:
    X[col] = pd.to_numeric(X[col], errors='coerce').fillna(0)

print(f"✅ Features: {X.columns.tolist()}")
print(f"✅ All features are numeric: {all(X.dtypes.apply(lambda x: np.issubdtype(x, np.number)))}")

# 3. Split data
print("\n📊 Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
print(f"✅ Train: {len(X_train)}, Test: {len(X_test)}")

# Scale the same features used for both training and prediction.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Train models
print("\n🤖 Training models...")

# نموذج 1: Random Forest
print("  Training Random Forest...")
rf_model = RandomForestClassifier(
    n_estimators=100, 
    random_state=42, 
    n_jobs=1,
    max_depth=10,
    min_samples_split=5
)
rf_model.fit(X_train_scaled, y_train)

# نموذج 2: Logistic Regression
print("  Training Logistic Regression...")
lr_model = LogisticRegression(
    random_state=42,
    max_iter=1000,
    C=1.0
)
lr_model.fit(X_train_scaled, y_train)

# اختيار أفضل نموذج
rf_pred = rf_model.predict(X_test_scaled)
rf_auc = roc_auc_score(y_test, rf_model.predict_proba(X_test_scaled)[:, 1])

lr_pred = lr_model.predict(X_test_scaled)
lr_auc = roc_auc_score(y_test, lr_model.predict_proba(X_test_scaled)[:, 1])

if rf_auc > lr_auc:
    best_model = rf_model
    best_name = "Random Forest"
    best_auc = rf_auc
else:
    best_model = lr_model
    best_name = "Logistic Regression"
    best_auc = lr_auc

print(f"✅ Best model: {best_name} (AUC: {best_auc:.4f})")

# 5. Evaluate best model
print("\n📈 Evaluating best model...")
y_pred = best_model.predict(X_test_scaled)
y_pred_proba = best_model.predict_proba(X_test_scaled)[:, 1]

metrics = {
    'accuracy': accuracy_score(y_test, y_pred),
    'precision': precision_score(y_test, y_pred),
    'recall': recall_score(y_test, y_pred),
    'f1': f1_score(y_test, y_pred),
    'roc_auc': roc_auc_score(y_test, y_pred_proba)
}

print("\n🎯 Test Metrics:")
for metric, value in metrics.items():
    print(f"  {metric}: {value:.4f}")

# 6. Feature importance (if available)
print("\n📊 Feature Importance:")
if hasattr(best_model, 'feature_importances_'):
    importance = best_model.feature_importances_
    for feat, imp in sorted(zip(X.columns, importance), key=lambda x: x[1], reverse=True):
        print(f"  {feat}: {imp:.4f}")
elif hasattr(best_model, 'coef_'):
    importance = np.abs(best_model.coef_[0])
    for feat, imp in sorted(zip(X.columns, importance), key=lambda x: x[1], reverse=True):
        print(f"  {feat}: {imp:.4f}")

# 7. Save model
print("\n💾 Saving model...")
os.makedirs('models', exist_ok=True)
joblib.dump(best_model, 'models/best_model.pkl')
joblib.dump(X.columns.tolist(), 'models/feature_names.pkl')
joblib.dump(metrics, 'models/metrics.pkl')

# Save the scaler used during model training
joblib.dump(scaler, 'models/scaler.pkl')

print("✅ Model saved to models/best_model.pkl")
print("✅ Feature names saved to models/feature_names.pkl")
print("✅ Metrics saved to models/metrics.pkl")

# 8. Test prediction
print("\n🔮 Testing prediction...")
sample = scaler.transform(X.iloc[0].values.reshape(1, -1))
pred = best_model.predict(sample)[0]
prob = best_model.predict_proba(sample)[0][1]
print(f"📋 Sample prediction: {'Churn' if pred == 1 else 'No Churn'}")
print(f"📋 Probability: {prob:.2%}")

# 9. Create simple API test
print("\n🌐 API Test...")
print("To start API, run:")
print("  uvicorn src.api:app --reload")

print("\n" + "="*60)
print("✅ Pipeline completed successfully!")
print("="*60)

# Save summary
with open('models/summary.txt', 'w') as f:
    f.write("="*60 + "\n")
    f.write("Customer Churn Prediction - Summary\n")
    f.write("="*60 + "\n\n")
    f.write(f"Best Model: {best_name}\n")
    f.write(f"ROC-AUC: {metrics['roc_auc']:.4f}\n")
    f.write(f"Accuracy: {metrics['accuracy']:.4f}\n")
    f.write(f"Precision: {metrics['precision']:.4f}\n")
    f.write(f"Recall: {metrics['recall']:.4f}\n")
    f.write(f"F1-Score: {metrics['f1']:.4f}\n")
    f.write("\nFeature Importance:\n")
    if hasattr(best_model, 'feature_importances_'):
        for feat, imp in sorted(zip(X.columns, best_model.feature_importances_), key=lambda x: x[1], reverse=True):
            f.write(f"  {feat}: {imp:.4f}\n")
    print("✅ Summary saved to models/summary.txt")