# 🏢 Kaltum — HR Employee Attrition Predictor

> A production-grade machine learning system that predicts employee attrition risk,
> deployed across three interfaces: a Flask web app, a FastAPI REST API, and a Streamlit analytics dashboard.

---

## 🧠 Models Trained

| Model               | Accuracy | F1    | ROC-AUC | CV-AUC |
|---------------------|----------|-------|---------|--------|
| Logistic Regression | 61.9%    | 0.371 | 0.661   | 0.620  |
| Random Forest       | 79.9%    | 0.000 | 0.633   | 0.603  |
| XGBoost             | 75.2%    | 0.141 | 0.593   | 0.584  |
| LightGBM            | 75.5%    | 0.122 | 0.615   | 0.556  |

**Best model: Logistic Regression** (selected by ROC-AUC — the right metric for imbalanced classification)

---

## 📁 Project Structure

```
kaltum_attrition/
├── data/
│   └── attrition.csv          # 1,470 employee records
├── models/
│   ├── best_model.pkl         # Trained best model
│   ├── scaler.pkl             # Feature scaler
│   ├── encoders.pkl           # Label encoders
│   ├── feature_names.pkl      # Feature list
│   └── meta.json              # Results + importance
├── train_models.py            # Train all 4 models + save
├── app_flask.py               # Flask web app (port 5000)
├── app_api.py                 # FastAPI REST API (port 8000)
├── app_streamlit.py           # Streamlit dashboard (port 8501)
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## 🚀 Quick Start

### Option A — Local (Python)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train models
python train_models.py

# 3. Run your preferred interface
python app_flask.py                          # Web form → localhost:5000
uvicorn app_api:app --reload --port 8000     # REST API → localhost:8000
streamlit run app_streamlit.py               # Dashboard → localhost:8501
```

### Option B — Docker (all three at once)

```bash
docker-compose up --build
```

| Service    | URL                        |
|------------|----------------------------|
| Flask UI   | http://localhost:5000      |
| FastAPI    | http://localhost:8000/docs |
| Streamlit  | http://localhost:8501      |

---

## 🔌 FastAPI Usage

**POST /predict**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Age": 29,
    "MonthlyIncome": 3200,
    "JobSatisfaction": 1,
    "OverTime": "Yes",
    "WorkLifeBalance": 1,
    "YearsAtCompany": 1,
    "MaritalStatus": "Single",
    "BusinessTravel": "Travel_Frequently"
  }'
```

**Response:**
```json
{
  "prediction": 1,
  "risk_level": "HIGH",
  "attrition_probability": 0.74,
  "retention_probability": 0.26,
  "model_used": "Logistic Regression",
  "recommendation": "⚠️ High flight risk — consider salary review, flexible hours, or career path discussion."
}
```

**GET /models** — View all model performance scores  
**GET /features** — View feature importances  
**GET /docs** — Interactive Swagger UI

---

## 🌐 Cloud Deployment

### Railway / Render (Flask)
```bash
# Set start command:
python app_flask.py
```

### Heroku
```bash
# Procfile:
web: python app_flask.py
```

### AWS EC2 / DigitalOcean
```bash
docker-compose up -d
```

---

## 🎯 Key Features

- **4 models compared** with accuracy, F1, ROC-AUC, and cross-validated AUC
- **Best model auto-selected** and persisted with joblib
- **Interactive Flask UI** with dark theme prediction form
- **FastAPI** with Pydantic validation, CORS, and Swagger docs
- **Streamlit dashboard** with analytics charts and live prediction
- **Dockerized** with docker-compose for all three services
- **Production patterns**: label encoding, scaling, feature defaults, error handling

---

## 📊 Why ROC-AUC Over Accuracy?

This dataset has ~20% attrition rate (imbalanced). A naive model that predicts "stays" 
for every employee achieves 80% accuracy — useless in practice.

ROC-AUC measures how well the model **ranks** risky employees above safe ones, 
regardless of the threshold — making it the correct primary metric here.

---

*Built for Kaltum — HR Analytics Platform*
