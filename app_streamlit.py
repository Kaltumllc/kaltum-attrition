"""
Kaltum HR Attrition Predictor — Streamlit Dashboard
Run: streamlit run app_streamlit.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib, json
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Kaltum HR Attrition", page_icon="🏢",
                   layout="wide", initial_sidebar_state="expanded")

@st.cache_resource
def load_artifacts():
    model    = joblib.load('models/best_model.pkl')
    scaler   = joblib.load('models/scaler.pkl')
    encoders = joblib.load('models/encoders.pkl')
    feats    = joblib.load('models/feature_names.pkl')
    with open('models/meta.json') as f:
        meta = json.load(f)
    df = pd.read_csv('data/attrition.csv')
    return model, scaler, encoders, feats, meta, df

model, scaler, encoders, feats, meta, df = load_artifacts()

st.sidebar.title("🏢 Kaltum HR Analytics")
page = st.sidebar.radio("Navigate", ["📊 Dashboard", "🔮 Predict", "📈 Model Comparison"])

# ── Dashboard ─────────────────────────────────────────────────────────────────
if page == "📊 Dashboard":
    st.title("Employee Attrition Analytics Dashboard")

    col1, col2, col3, col4 = st.columns(4)
    total = len(df)
    left  = df['Attrition'].sum()
    rate  = left / total * 100
    col1.metric("👥 Total Employees", f"{total:,}")
    col2.metric("🚪 Attrition Cases", f"{left:,}")
    col3.metric("📉 Attrition Rate", f"{rate:.1f}%")
    col4.metric("🏆 Best Model", meta['best_model'])

    st.markdown("---")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), facecolor='#1e293b')
    for ax in axes:
        ax.set_facecolor('#1e293b')
        ax.tick_params(colors='#94a3b8')
        for spine in ax.spines.values():
            spine.set_edgecolor('#334155')

    yes_code = encoders['OverTime'].transform(['Yes'])[0]
    no_code  = encoders['OverTime'].transform(['No'])[0]
    ot_rates = [
        df[df['OverTime']==no_code]['Attrition'].mean()*100,
        df[df['OverTime']==yes_code]['Attrition'].mean()*100,
    ]
    bars = axes[0].bar(['No OT', 'OT'], ot_rates, color=['#34d399','#f87171'], width=0.5)
    axes[0].set_title('Attrition by Overtime', color='white', fontsize=12, pad=10)
    axes[0].set_ylabel('Attrition Rate (%)', color='#94a3b8')
    for bar, val in zip(bars, ot_rates):
        axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                     f'{val:.1f}%', ha='center', color='white', fontsize=10)

    js_rates = [df[df['JobSatisfaction']==i]['Attrition'].mean()*100 for i in [1,2,3,4]]
    axes[1].bar([1,2,3,4], js_rates, color=['#f87171','#fb923c','#facc15','#34d399'], width=0.6)
    axes[1].set_title('Attrition by Job Satisfaction', color='white', fontsize=12, pad=10)
    axes[1].set_xlabel('Satisfaction Level', color='#94a3b8')
    axes[1].set_ylabel('Attrition Rate (%)', color='#94a3b8')
    axes[1].set_xticks([1,2,3,4])
    axes[1].set_xticklabels(['Low','Fair','Good','High'], color='#94a3b8')

    axes[2].hist(df[df['Attrition']==0]['Age'], bins=20, alpha=0.6, color='#34d399', label='Stayed')
    axes[2].hist(df[df['Attrition']==1]['Age'], bins=20, alpha=0.6, color='#f87171', label='Left')
    axes[2].set_title('Age Distribution by Attrition', color='white', fontsize=12, pad=10)
    axes[2].set_xlabel('Age', color='#94a3b8')
    axes[2].legend(facecolor='#334155', labelcolor='white')

    plt.tight_layout()
    st.pyplot(fig)

    if meta.get('feature_importance'):
        st.subheader("🎯 Top Feature Importances")
        fi = pd.Series(meta['feature_importance']).sort_values(ascending=True)
        fig2, ax = plt.subplots(figsize=(10, 4), facecolor='#1e293b')
        ax.set_facecolor('#1e293b')
        ax.tick_params(colors='#94a3b8')
        for spine in ax.spines.values(): spine.set_edgecolor('#334155')
        ax.barh(fi.index, fi.values, color='#6366f1')
        ax.set_title('Feature Importance (Best Model)', color='white')
        ax.set_xlabel('Importance', color='#94a3b8')
        plt.tight_layout()
        st.pyplot(fig2)

# ── Predict ───────────────────────────────────────────────────────────────────
elif page == "🔮 Predict":
    st.title("🔮 Employee Attrition Risk Predictor")
    st.caption(f"Using: **{meta['best_model']}** (best by ROC-AUC)")

    col1, col2, col3 = st.columns(3)
    with col1:
        age        = st.slider("Age", 18, 60, 32)
        income     = st.number_input("Monthly Income ($)", 1000, 20000, 5000, step=500)
        job_sat    = st.select_slider("Job Satisfaction", [1,2,3,4], value=3)
        wlb        = st.select_slider("Work-Life Balance", [1,2,3,4], value=3)
        env_sat    = st.select_slider("Environment Satisfaction", [1,2,3,4], value=3)
    with col2:
        yrs_co     = st.slider("Years at Company", 0, 40, 5)
        total_yrs  = st.slider("Total Working Years", 0, 40, 10)
        dist       = st.slider("Distance From Home", 1, 29, 5)
        overtime   = st.selectbox("Overtime", ["No", "Yes"])
        travel     = st.selectbox("Business Travel", ["Non-Travel","Travel_Rarely","Travel_Frequently"])
    with col3:
        marital    = st.selectbox("Marital Status", ["Single","Married","Divorced"])
        job_level  = st.slider("Job Level", 1, 5, 2)
        stock      = st.slider("Stock Option Level", 0, 3, 1)
        involvement= st.select_slider("Job Involvement", [1,2,3,4], value=3)
        num_cos    = st.slider("Num Companies Worked", 0, 9, 2)
        hike       = st.slider("% Salary Hike", 11, 25, 14)

    if st.button("⚡ Predict Attrition Risk", use_container_width=True, type="primary"):
        provided = {
            'Age': age, 'MonthlyIncome': income, 'JobSatisfaction': job_sat,
            'WorkLifeBalance': wlb, 'EnvironmentSatisfaction': env_sat,
            'YearsAtCompany': yrs_co, 'TotalWorkingYears': total_yrs,
            'DistanceFromHome': dist, 'OverTime': overtime, 'BusinessTravel': travel,
            'MaritalStatus': marital, 'JobLevel': job_level, 'StockOptionLevel': stock,
            'JobInvolvement': involvement, 'NumCompaniesWorked': num_cos,
            'PercentSalaryHike': hike,
        }
        cat_defaults = {
            'Department': 'Research & Development',
            'Gender': 'Male',
        }
        num_defaults = {
            'DailyRate': 800, 'Education': 3, 'HourlyRate': 65, 'MonthlyRate': 14000,
            'PerformanceRating': 3, 'RelationshipSatisfaction': 3,
            'TrainingTimesLastYear': 3, 'YearsInCurrentRole': 4,
            'YearsSinceLastPromotion': 2, 'YearsWithCurrManager': 4,
        }
        row = {}
        for feat in feats:
            if feat in provided:
                val = provided[feat]
                if feat in encoders:
                    try: val = int(encoders[feat].transform([str(val)])[0])
                    except: val = 0
                else: val = float(val)
            elif feat in cat_defaults:
                try: val = int(encoders[feat].transform([cat_defaults[feat]])[0])
                except: val = 0
            else:
                val = float(num_defaults.get(feat, 0))
            row[feat] = val

        X = pd.DataFrame([row])
        if meta['use_scaled']:
            X = pd.DataFrame(scaler.transform(X), columns=feats)

        pred  = int(model.predict(X)[0])
        proba = float(model.predict_proba(X)[0][1])

        st.markdown("---")
        if pred == 1:
            st.error(f"⚠️ HIGH ATTRITION RISK — {proba*100:.1f}% probability of leaving")
            st.warning("Recommended Actions: Review compensation, discuss career growth, consider schedule flexibility.")
        else:
            st.success(f"✅ LOW ATTRITION RISK — {proba*100:.1f}% probability of leaving")
            st.info("Employee appears well-engaged. Continue current support and recognition practices.")

        st.progress(proba, text=f"Attrition Probability: {proba*100:.1f}%")

# ── Model Comparison ──────────────────────────────────────────────────────────
elif page == "📈 Model Comparison":
    st.title("📈 Model Performance Comparison")
    results = meta['results']

    # Build dataframe from whatever columns exist in results
    rows = []
    for model_name, scores in results.items():
        row = {'Model': model_name}
        row.update(scores)
        rows.append(row)
    df_res = pd.DataFrame(rows)

    st.dataframe(df_res, use_container_width=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), facecolor='#1e293b')
    for ax in axes:
        ax.set_facecolor('#1e293b')
        ax.tick_params(colors='#94a3b8')
        for spine in ax.spines.values(): spine.set_edgecolor('#334155')

    models_list = df_res['Model'].tolist()
    colors = ['#6366f1' if m == meta['best_model'] else '#475569' for m in models_list]

    axes[0].bar(models_list, df_res['roc_auc'], color=colors)
    axes[0].set_title('ROC-AUC by Model', color='white')
    axes[0].set_ylim(0.4, 0.8)
    axes[0].set_xticklabels(models_list, rotation=20, ha='right', color='white', fontsize=9)
    axes[0].set_ylabel('ROC-AUC', color='#94a3b8')

    axes[1].bar(models_list, df_res['f1'], color=colors)
    axes[1].set_title('F1 Score by Model', color='white')
    axes[1].set_xticklabels(models_list, rotation=20, ha='right', color='white', fontsize=9)
    axes[1].set_ylabel('F1 Score', color='#94a3b8')

    best_patch = mpatches.Patch(color='#6366f1', label='Best Model')
    axes[0].legend(handles=[best_patch], facecolor='#334155', labelcolor='white')

    plt.tight_layout()
    st.pyplot(fig)

    st.subheader("🔍 Why These Scores?")
    st.markdown("""
    - **Accuracy** can be misleading on imbalanced data (80% stayed = 80% accuracy by just predicting "stay" always)
    - **F1 Score** balances precision and recall — important for catching actual leavers
    - **ROC-AUC** measures the model's ability to rank risky employees above safe ones — most reliable for this task
    """)