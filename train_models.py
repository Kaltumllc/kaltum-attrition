"""
Kaltum HR Attrition Predictor
Train & Compare: Logistic Regression, Random Forest, XGBoost, LightGBM
"""

import pandas as pd
import numpy as np
import joblib
import json
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             classification_report, confusion_matrix)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# ── 1. Load & Preprocess ────────────────────────────────────────────────────
df = pd.read_csv('data/attrition.csv')
print(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns")
print(f"Attrition rate: {df['Attrition'].mean():.1%}\n")

# Encode categoricals
cat_cols = df.select_dtypes(include='object').columns.tolist()
encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

X = df.drop('Attrition', axis=1)
y = df['Attrition']

feature_names = X.columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale for Logistic Regression
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ── 2. Define Models ────────────────────────────────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42, n_jobs=-1),
    "XGBoost":             XGBClassifier(n_estimators=200, scale_pos_weight=4, random_state=42,
                                         eval_metric='logloss', verbosity=0),
    "LightGBM":            LGBMClassifier(n_estimators=200, class_weight='balanced', random_state=42,
                                          verbose=-1),
}

# ── 3. Train & Evaluate ─────────────────────────────────────────────────────
results = {}
trained_models = {}

print("=" * 60)
print(f"{'Model':<25} {'Accuracy':>9} {'F1':>8} {'ROC-AUC':>9} {'CV-AUC':>9}")
print("=" * 60)

best_score = 0
best_model_name = ""

for name, model in models.items():
    use_scaled = (name == "Logistic Regression")
    Xtr = X_train_scaled if use_scaled else X_train
    Xte = X_test_scaled  if use_scaled else X_test

    model.fit(Xtr, y_train)
    y_pred  = model.predict(Xte)
    y_proba = model.predict_proba(Xte)[:, 1]

    acc     = accuracy_score(y_test, y_pred)
    f1      = f1_score(y_test, y_pred)
    roc     = roc_auc_score(y_test, y_proba)
    cv_auc  = cross_val_score(model, Xtr, y_train, cv=5,
                               scoring='roc_auc', n_jobs=-1).mean()

    results[name] = {"accuracy": round(acc,4), "f1": round(f1,4),
                     "roc_auc": round(roc,4), "cv_auc": round(cv_auc,4)}
    trained_models[name] = model

    print(f"{name:<25} {acc:>9.4f} {f1:>8.4f} {roc:>9.4f} {cv_auc:>9.4f}")

    if roc > best_score:
        best_score = roc
        best_model_name = name

print("=" * 60)
print(f"\n🏆 Best model: {best_model_name} (ROC-AUC: {best_score:.4f})")

# ── 4. Feature Importance (best tree model) ─────────────────────────────────
best_model = trained_models[best_model_name]
if hasattr(best_model, 'feature_importances_'):
    fi = pd.Series(best_model.feature_importances_, index=feature_names)
    fi = fi.sort_values(ascending=False).head(10)
    print("\nTop 10 Feature Importances:")
    for feat, imp in fi.items():
        print(f"  {feat:<30} {imp:.4f}")
    fi_dict = fi.to_dict()
else:
    fi_dict = {}

# ── 5. Save Artifacts ───────────────────────────────────────────────────────
use_scaled_best = (best_model_name == "Logistic Regression")
joblib.dump(best_model,    'models/best_model.pkl')
joblib.dump(scaler,        'models/scaler.pkl')
joblib.dump(encoders,      'models/encoders.pkl')
joblib.dump(feature_names, 'models/feature_names.pkl')

meta = {
    "best_model": best_model_name,
    "use_scaled": use_scaled_best,
    "results": results,
    "feature_importance": fi_dict,
    "feature_names": feature_names,
}
with open('models/meta.json', 'w') as f:
    json.dump(meta, f, indent=2)

print("\n✅ All artifacts saved to models/")
print("   best_model.pkl | scaler.pkl | encoders.pkl | meta.json")
