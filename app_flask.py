"""
Kaltum HR Attrition Predictor — Flask Web App
Run: python app_flask.py
Visit: http://localhost:5000
"""

from flask import Flask, render_template_string, request, jsonify
import joblib, json, numpy as np, pandas as pd

app = Flask(__name__)

# Load artifacts
model   = joblib.load('models/best_model.pkl')
scaler  = joblib.load('models/scaler.pkl')
encoders= joblib.load('models/encoders.pkl')
feats   = joblib.load('models/feature_names.pkl')
with open('models/meta.json') as f:
    meta = json.load(f)

HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Kaltum — HR Attrition Predictor</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: 'Segoe UI', sans-serif; background: #0f172a; color: #e2e8f0; min-height: 100vh; }
    header { background: linear-gradient(135deg, #1e40af, #7c3aed); padding: 24px 40px; }
    header h1 { font-size: 1.8rem; font-weight: 700; }
    header p  { color: #bfdbfe; margin-top: 4px; font-size: .95rem; }
    .container { max-width: 900px; margin: 40px auto; padding: 0 20px; }
    .card { background: #1e293b; border-radius: 12px; padding: 28px; margin-bottom: 24px; border: 1px solid #334155; }
    .card h2 { font-size: 1.1rem; color: #94a3b8; margin-bottom: 20px; text-transform: uppercase; letter-spacing: .05em; }
    .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 16px; }
    label { display: block; font-size: .85rem; color: #94a3b8; margin-bottom: 6px; }
    input, select {
      width: 100%; padding: 8px 12px; background: #0f172a; border: 1px solid #475569;
      border-radius: 8px; color: #e2e8f0; font-size: .9rem;
    }
    input:focus, select:focus { outline: none; border-color: #6366f1; }
    button {
      width: 100%; padding: 14px; background: linear-gradient(135deg, #1e40af, #7c3aed);
      color: white; border: none; border-radius: 10px; font-size: 1rem;
      font-weight: 600; cursor: pointer; transition: opacity .2s;
    }
    button:hover { opacity: .88; }
    #result { display: none; text-align: center; padding: 24px; }
    #result .risk { font-size: 3rem; font-weight: 800; }
    #result .risk.high { color: #f87171; }
    #result .risk.low  { color: #34d399; }
    #result .label { font-size: 1.1rem; color: #94a3b8; margin-top: 8px; }
    #result .prob  { font-size: 1.3rem; margin-top: 12px; }
    .bar-wrap { background: #0f172a; border-radius: 99px; height: 12px; margin-top: 16px; }
    .bar-fill { height: 12px; border-radius: 99px; transition: width 1s ease; }
    .model-table { width: 100%; border-collapse: collapse; }
    .model-table th, .model-table td { padding: 10px 14px; text-align: left; border-bottom: 1px solid #334155; font-size: .9rem; }
    .model-table th { color: #94a3b8; font-size: .8rem; text-transform: uppercase; }
    .badge { display: inline-block; padding: 2px 10px; border-radius: 99px; font-size: .75rem; font-weight: 600; }
    .badge.best { background: #1e40af33; color: #60a5fa; }
  </style>
</head>
<body>
<header>
  <h1>🏢 Kaltum HR Attrition Predictor</h1>
  <p>Predict employee flight risk using {{ meta.best_model }} (best model by ROC-AUC)</p>
</header>

<div class="container">

  <!-- Model Comparison -->
  <div class="card">
    <h2>📊 Model Comparison</h2>
    <table class="model-table">
      <tr><th>Model</th><th>Accuracy</th><th>F1</th><th>ROC-AUC</th><th>CV-AUC</th></tr>
      {% for name, scores in meta.results.items() %}
      <tr>
        <td>{{ name }} {% if name == meta.best_model %}<span class="badge best">Best</span>{% endif %}</td>
        <td>{{ "%.1f"|format(scores.accuracy*100) }}%</td>
        <td>{{ "%.3f"|format(scores.f1) }}</td>
        <td>{{ "%.3f"|format(scores.roc_auc) }}</td>
        <td>{{ "%.3f"|format(scores.cv_auc) }}</td>
      </tr>
      {% endfor %}
    </table>
  </div>

  <!-- Prediction Form -->
  <div class="card">
    <h2>🔮 Predict Employee Attrition Risk</h2>
    <form id="predForm">
      <div class="grid">
        <div><label>Age</label><input name="Age" type="number" value="32" min="18" max="60"></div>
        <div><label>Monthly Income ($)</label><input name="MonthlyIncome" type="number" value="5000"></div>
        <div><label>Job Satisfaction (1-4)</label><input name="JobSatisfaction" type="number" value="3" min="1" max="4"></div>
        <div><label>Work-Life Balance (1-4)</label><input name="WorkLifeBalance" type="number" value="3" min="1" max="4"></div>
        <div><label>Environment Satisfaction</label><input name="EnvironmentSatisfaction" type="number" value="3" min="1" max="4"></div>
        <div><label>Years at Company</label><input name="YearsAtCompany" type="number" value="5" min="0"></div>
        <div><label>Total Working Years</label><input name="TotalWorkingYears" type="number" value="10" min="0"></div>
        <div><label>Distance From Home</label><input name="DistanceFromHome" type="number" value="5" min="1"></div>
        <div><label>Overtime</label>
          <select name="OverTime"><option value="No">No</option><option value="Yes">Yes</option></select>
        </div>
        <div><label>Business Travel</label>
          <select name="BusinessTravel">
            <option value="Non-Travel">Non-Travel</option>
            <option value="Travel_Rarely" selected>Travel Rarely</option>
            <option value="Travel_Frequently">Travel Frequently</option>
          </select>
        </div>
        <div><label>Marital Status</label>
          <select name="MaritalStatus">
            <option value="Single">Single</option>
            <option value="Married" selected>Married</option>
            <option value="Divorced">Divorced</option>
          </select>
        </div>
        <div><label>Job Level (1-5)</label><input name="JobLevel" type="number" value="2" min="1" max="5"></div>
        <div><label>Stock Option Level</label><input name="StockOptionLevel" type="number" value="1" min="0" max="3"></div>
        <div><label>Job Involvement (1-4)</label><input name="JobInvolvement" type="number" value="3" min="1" max="4"></div>
        <div><label>Num Companies Worked</label><input name="NumCompaniesWorked" type="number" value="2" min="0"></div>
        <div><label>% Salary Hike</label><input name="PercentSalaryHike" type="number" value="14" min="11" max="25"></div>
      </div>
      <br>
      <button type="button" onclick="predict()">⚡ Predict Attrition Risk</button>
    </form>

    <div id="result">
      <div class="risk" id="riskLabel"></div>
      <div class="label" id="riskDesc"></div>
      <div class="prob" id="probText"></div>
      <div class="bar-wrap"><div class="bar-fill" id="barFill"></div></div>
    </div>
  </div>
</div>

<script>
async function predict() {
  const form = document.getElementById('predForm');
  const data = {};
  new FormData(form).forEach((v,k) => data[k] = v);
  const resp = await fetch('/predict', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify(data)
  });
  const r = await resp.json();
  const res = document.getElementById('result');
  res.style.display = 'block';
  const pct = Math.round(r.attrition_probability * 100);
  document.getElementById('riskLabel').textContent = r.prediction === 1 ? '⚠️ HIGH RISK' : '✅ LOW RISK';
  document.getElementById('riskLabel').className = 'risk ' + (r.prediction === 1 ? 'high' : 'low');
  document.getElementById('riskDesc').textContent = r.prediction === 1
    ? 'This employee is likely to leave. Consider retention actions.'
    : 'This employee is likely to stay. Engagement looks healthy.';
  document.getElementById('probText').textContent = `Attrition Probability: ${pct}%`;
  const bar = document.getElementById('barFill');
  bar.style.width = pct + '%';
  bar.style.background = pct > 50 ? '#f87171' : '#34d399';
}
</script>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(HTML, meta=meta)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    row = {}
    cat_defaults = {
        'BusinessTravel': 'Travel_Rarely', 'Department': 'Research & Development',
        'EducationField': 'Life Sciences', 'Gender': 'Male',
        'JobRole': 'Research Scientist', 'MaritalStatus': 'Married', 'OverTime': 'No'
    }
    num_defaults = {
        'DailyRate': 800, 'Education': 3, 'HourlyRate': 65,
        'MonthlyRate': 14000, 'PerformanceRating': 3,
        'RelationshipSatisfaction': 3, 'TrainingTimesLastYear': 3,
        'YearsInCurrentRole': 4, 'YearsSinceLastPromotion': 2,
        'YearsWithCurrManager': 4
    }
    for feat in feats:
        if feat in data:
            val = data[feat]
            if feat in encoders:
                try:
                    val = encoders[feat].transform([val])[0]
                except:
                    val = 0
            else:
                try:
                    val = float(val)
                except:
                    val = 0.0
        elif feat in cat_defaults:
            try:
                val = encoders[feat].transform([cat_defaults[feat]])[0]
            except:
                val = 0
        else:
            val = num_defaults.get(feat, 0)
        row[feat] = val

    X = np.array([[row[f] for f in feats]])
    if meta['use_scaled']:
        X = scaler.transform(X)

    pred  = int(model.predict(X)[0])
    proba = float(model.predict_proba(X)[0][1])
    return jsonify({'prediction': pred, 'attrition_probability': round(proba, 4),
                    'risk_level': 'HIGH' if pred == 1 else 'LOW'})

@app.route('/api/models')
def api_models():
    return jsonify(meta['results'])

if __name__ == '__main__':
    print("🚀 Flask app running at http://localhost:5000")
    app.run(debug=True, port=5000)
