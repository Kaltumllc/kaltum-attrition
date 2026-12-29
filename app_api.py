"""
Kaltum HR Attrition Predictor — FastAPI REST API
Run:  uvicorn app_api:app --reload --port 8000
Docs: http://localhost:8000/docs
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
import joblib, json, os, numpy as np

# ── Load Artifacts ──────────────────────────────────────────────────────────
model    = joblib.load('models/best_model.pkl')
scaler   = joblib.load('models/scaler.pkl')
encoders = joblib.load('models/encoders.pkl')
feats    = joblib.load('models/feature_names.pkl')
with open('models/meta.json') as f:
    meta = json.load(f)

# ── App ─────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Kaltum HR Attrition API",
    description="Predict employee attrition risk using ML models trained on IBM HR data.",
    version="1.0.0"
)
_allowed_origins = [
    o.strip()
    for o in os.getenv(
        "ALLOWED_ORIGINS",
        "https://kaltum.com,https://www.kaltum.com,http://localhost:8501,http://localhost:3000",
    ).split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

# ── Schemas ─────────────────────────────────────────────────────────────────
class EmployeeInput(BaseModel):
    Age: int = Field(32, ge=18, le=65, description="Employee age")
    MonthlyIncome: float = Field(5000, description="Monthly income in USD")
    JobSatisfaction: int = Field(3, ge=1, le=4, description="1=Low, 4=Very High")
    WorkLifeBalance: int = Field(3, ge=1, le=4)
    EnvironmentSatisfaction: int = Field(3, ge=1, le=4)
    YearsAtCompany: int = Field(5, ge=0)
    TotalWorkingYears: int = Field(10, ge=0)
    DistanceFromHome: int = Field(5, ge=1, le=30)
    OverTime: str = Field("No", description="Yes or No")
    BusinessTravel: str = Field("Travel_Rarely",
        description="Non-Travel | Travel_Rarely | Travel_Frequently")
    MaritalStatus: str = Field("Married",
        description="Single | Married | Divorced")
    JobLevel: int = Field(2, ge=1, le=5)
    StockOptionLevel: int = Field(1, ge=0, le=3)
    JobInvolvement: int = Field(3, ge=1, le=4)
    NumCompaniesWorked: int = Field(2, ge=0, le=9)
    PercentSalaryHike: int = Field(14, ge=11, le=25)

class PredictionResponse(BaseModel):
    prediction: int
    risk_level: str
    attrition_probability: float
    retention_probability: float
    model_used: str
    recommendation: str

class ModelsResponse(BaseModel):
    models: dict
    best_model: str

# ── Helper ───────────────────────────────────────────────────────────────────
CAT_DEFAULTS = {
    'Department': 'Research & Development', 'EducationField': 'Life Sciences',
    'Gender': 'Male', 'JobRole': 'Research Scientist',
}
NUM_DEFAULTS = {
    'DailyRate': 800, 'Education': 3, 'HourlyRate': 65, 'MonthlyRate': 14000,
    'PerformanceRating': 3, 'RelationshipSatisfaction': 3,
    'TrainingTimesLastYear': 3, 'YearsInCurrentRole': 4,
    'YearsSinceLastPromotion': 2, 'YearsWithCurrManager': 4,
}

def build_feature_vector(emp: EmployeeInput) -> np.ndarray:
    provided = emp.dict()
    row = {}
    for feat in feats:
        if feat in provided:
            val = provided[feat]
            if feat in encoders:
                try:
                    val = int(encoders[feat].transform([str(val)])[0])
                except Exception:
                    val = 0
            else:
                val = float(val)
        elif feat in CAT_DEFAULTS:
            try:
                val = int(encoders[feat].transform([CAT_DEFAULTS[feat]])[0])
            except Exception:
                val = 0
        else:
            val = float(NUM_DEFAULTS.get(feat, 0))
        row[feat] = val
    return np.array([[row[f] for f in feats]])

# ── Routes ───────────────────────────────────────────────────────────────────
@app.get("/", tags=["Health"])
def root():
    return {"status": "ok", "service": "Kaltum HR Attrition API",
            "best_model": meta['best_model'], "docs": "/docs"}

@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(employee: EmployeeInput):
    try:
        X = build_feature_vector(employee)
        if meta['use_scaled']:
            X = scaler.transform(X)
        pred  = int(model.predict(X)[0])
        proba = float(model.predict_proba(X)[0][1])
        rec = (
            "⚠️ High flight risk — consider salary review, flexible hours, or career path discussion."
            if pred == 1 else
            "✅ Employee appears engaged — maintain current support and recognition practices."
        )
        return PredictionResponse(
            prediction=pred,
            risk_level="HIGH" if pred == 1 else "LOW",
            attrition_probability=round(proba, 4),
            retention_probability=round(1 - proba, 4),
            model_used=meta['best_model'],
            recommendation=rec,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/models", response_model=ModelsResponse, tags=["Models"])
def get_models():
    return ModelsResponse(models=meta['results'], best_model=meta['best_model'])

@app.get("/features", tags=["Models"])
def get_features():
    return {"features": feats, "feature_importance": meta.get("feature_importance", {})}

@app.get("/health", tags=["Health"])
def health():
    return {"status": "healthy", "model_loaded": True, "num_features": len(feats)}
