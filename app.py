import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb


# ============================================================
# Page configuration
# ============================================================
st.set_page_config(
    page_title="Alzheimer's Prediction",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "alzheimers_xgb.json"
META_PATH = BASE_DIR / "alzheimers_meta.json"
DATA_PATH = BASE_DIR / "alzheimers_disease_data.csv"  # optional, used for EDA tab


# ============================================================
# Custom UI
# ============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600&display=swap');

:root {
    --plum:#3A3A3A; --violet:#666666; --violet-dark:#4A4A4A;
    --rose:#666666; --paper:#F7F7F7; --white:#FFFFFF;
    --ink:#29232B; --muted:#77707B; --line:#E8E1EA;
}
.stApp { background:var(--paper); color:var(--ink); font-family:'DM Sans',sans-serif; }
.block-container { max-width:1380px; padding:2.2rem 4rem 4rem; }
[data-testid="stSidebar"] { background:#F2F2F2; border-right:1px solid var(--line); }
h1,h2,h3 { font-family:'Playfair Display',serif !important; color:var(--plum) !important; }
h1 { font-size:3.2rem !important; line-height:1.05 !important; }
h2 { font-size:2.25rem !important; }
h3 { font-size:1.35rem !important; }

.hero {
    padding:3rem 3.4rem; border-radius:30px;
    background:linear-gradient(135deg,#EEE8F2 0%,#F9F6FA 58%,#E8DFEA 100%);
    border:1px solid #E5DDE8; margin-bottom:1.8rem; position:relative; overflow:hidden;
}
.hero:after {
    content:""; position:absolute; width:330px; height:330px; right:-90px; top:-120px;
    border-radius:50%; background:rgba(117,112,137,.13);
}
.hero h1 { margin:0 0 .6rem 0; position:relative; z-index:2; }
.hero p { max-width:760px; color:#6D6570; font-size:1.08rem; line-height:1.7; position:relative; z-index:2; margin:0; }

.pill { display:inline-block; padding:.45rem .75rem; border:1px solid #DCD3E2; background:rgba(255,255,255,.62); border-radius:999px; margin:.25rem .25rem .1rem 0; font-size:.78rem; color:var(--violet-dark); }
.card { background:var(--white); border:1px solid var(--line); border-radius:22px; box-shadow:0 10px 35px rgba(76,31,57,.045); padding:1.35rem 1.45rem; }

.result-card {
    width:100%; box-sizing:border-box; border-radius:22px; padding:1.8rem 2.2rem; margin:1rem 0;
    min-height:170px; border:1px solid var(--line); display:flex; flex-direction:column;
    justify-content:center; box-shadow:0 8px 28px rgba(76,31,57,.045);
}
.result-card.high { background:#F8EEEE; }
.result-card.low { background:#F0F4F0; }
.result-card .result-label { font-size:.82rem; text-transform:uppercase; letter-spacing:.17em; font-weight:700; color:var(--plum); margin-bottom:.4rem; }
.result-card .result-sub { font-family:'Playfair Display',serif; font-size:1.8rem; line-height:1.15; font-weight:600; color:var(--plum); }

.model-info-card { background:var(--white); border:1px solid var(--line); border-radius:18px; padding:1rem 1.2rem; margin-bottom:.8rem; }
.model-info-label { color:var(--muted); font-size:.74rem; text-transform:uppercase; letter-spacing:.1em; }
.model-info-value { color:var(--plum); font-family:'Playfair Display',serif; font-size:1.6rem; margin-top:.2rem; }

.stButton > button { border-radius:999px; border:1px solid #D0D0D0; background:#E6E6E6; color:#333333; padding:.65rem 1.2rem; font-weight:600; }
.stButton > button:hover { background:#D8D8D8; border-color:#C8C8C8; color:#222222; }
.stTabs [data-baseweb="tab-list"] { gap:2rem; border-bottom:1px solid var(--line); }
.stTabs [data-baseweb="tab"] { color:var(--muted); font-weight:600; padding-left:0; padding-right:0; }
.stTabs [aria-selected="true"] { color:var(--plum) !important; }
[data-testid="stMetric"] { background:var(--white); border:1px solid var(--line); border-radius:18px; padding:1rem; }
div[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:18px; overflow:hidden; }
hr { border-color:var(--line); }
.disclaimer { background:#FFF8E6; border:1px solid #F0E0B0; border-radius:14px; padding:.8rem 1rem; font-size:.86rem; color:#6B5A1E; line-height:1.55; }
.footer { text-align:center; color:#938B95; font-size:.75rem; padding:3rem 0 1rem; }

/* Keep Streamlit's native text readable in both Light and Dark mode. */
.stApp [data-testid="stMarkdownContainer"],
.stApp [data-testid="stCaptionContainer"],
.stApp label,
.stApp [data-testid="stText"] { color: var(--st-text-color, var(--ink)); }
.stApp input, .stApp textarea, .stApp [data-baseweb="select"] * { color: var(--st-text-color, var(--ink)); }

@media (max-width:900px) {
    .block-container { padding:1.2rem 1rem 3rem; }
    .hero { padding:2rem 1.4rem; border-radius:22px; }
    h1 { font-size:2.2rem !important; }
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# Model metadata and notebook evaluation results
# ============================================================
# Feature names must match the training data exactly (32 features).
FEATURE_COLUMNS = [
    "Age", "Gender", "Ethnicity", "EducationLevel", "BMI", "Smoking",
    "AlcoholConsumption", "PhysicalActivity", "DietQuality", "SleepQuality",
    "FamilyHistoryAlzheimers", "CardiovascularDisease", "Diabetes", "Depression",
    "HeadInjury", "Hypertension", "SystolicBP", "DiastolicBP", "CholesterolTotal",
    "CholesterolLDL", "CholesterolHDL", "CholesterolTriglycerides", "MMSE",
    "FunctionalAssessment", "MemoryComplaints", "BehavioralProblems", "ADL",
    "Confusion", "Disorientation", "PersonalityChanges",
    "DifficultyCompletingTasks", "Forgetfulness",
]

GENDER = {"Male": 0, "Female": 1}
ETHNICITY = {"Caucasian": 0, "African American": 1, "Asian": 2, "Other": 3}
EDUCATION = {"None": 0, "High School": 1, "Bachelor's": 2, "Higher": 3}
YES_NO = {"No": 0, "Yes": 1}

# 5-fold stratified CV on the training subset (baseline models, notebook Section 5)
BASELINE_RESULTS = pd.DataFrame(
    [
        ["XGBoost", 0.9214, 0.9546, 0.9384, 0.9053, 0.9384, 0.9455],
        ["Gradient Boosting", 0.9208, 0.9503, 0.9343, 0.9218, 0.9199, 0.9440],
        ["Random Forest", 0.9048, 0.9525, 0.9249, 0.8622, 0.9521, 0.9360],
        ["AdaBoost", 0.8972, 0.9479, 0.9182, 0.8888, 0.9073, 0.9287],
        ["Decision Tree", 0.8501, 0.8839, 0.7783, 0.8477, 0.8530, 0.8945],
        ["Logistic Regression", 0.7578, 0.9049, 0.8445, 0.7223, 0.8000, 0.8378],
        ["SVM (RBF)", 0.7174, 0.8915, 0.8193, 0.6523, 0.7985, 0.8189],
        ["KNN", 0.4725, 0.6958, 0.5233, 0.3827, 0.6201, 0.6989],
    ],
    columns=["Model", "F1", "ROC-AUC", "PR-AUC", "Recall", "Precision", "Accuracy"],
)

TUNED_RESULTS = pd.DataFrame(
    [
        ["XGBoost", 0.9341],
        ["Gradient Boosting", 0.9294],
        ["Random Forest", 0.9264],
    ],
    columns=["Model", "Best CV F1 (after tuning)"],
)

# Final hold-out test results (430 patients), threshold = 0.43
FINAL_TEST = {
    "Accuracy": 0.9512,
    "Precision": 0.9396,
    "Recall": 0.9211,
    "F1-Score": 0.9302,
    "ROC-AUC": 0.9423,
    "PR-AUC": 0.9309,
}


# ============================================================
# Load artifacts
# ============================================================
@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists() or not META_PATH.exists():
        raise FileNotFoundError("alzheimers_xgb.json or alzheimers_meta.json not found")
    booster = xgb.Booster()
    booster.load_model(str(MODEL_PATH))
    meta = json.loads(META_PATH.read_text())
    return booster, float(meta["threshold"]), str(meta["model_name"]), meta


@st.cache_data
def load_dataset():
    if not DATA_PATH.exists():
        return None
    return pd.read_csv(DATA_PATH)


try:
    model, threshold, model_name, meta = load_artifacts()
except Exception as exc:
    st.error(f"Unable to load the project model: {exc}")
    st.stop()

dataset = load_dataset()
importance_df = pd.DataFrame(
    {"Feature": meta["feature_names"], "Importance": meta["importances"]}
).sort_values("Importance", ascending=False)

# Column order the model was trained on (matches the notebook's ColumnTransformer)
NUM_COLS = ["Age", "BMI", "AlcoholConsumption", "PhysicalActivity", "DietQuality",
            "SleepQuality", "SystolicBP", "DiastolicBP", "CholesterolTotal",
            "CholesterolLDL", "CholesterolHDL", "CholesterolTriglycerides",
            "MMSE", "FunctionalAssessment", "ADL"]
BIN_COLS = ["Gender", "Smoking", "FamilyHistoryAlzheimers", "CardiovascularDisease",
            "Diabetes", "Depression", "HeadInjury", "Hypertension", "MemoryComplaints",
            "BehavioralProblems", "Confusion", "Disorientation", "PersonalityChanges",
            "DifficultyCompletingTasks", "Forgetfulness"]


def predict_probability(df):
    """Rebuild the 38 model features (15 numeric + 4 ethnicity + 4 education + 15 binary)
    exactly like the notebook's ColumnTransformer, then return P(Alzheimer's)."""
    r = df.iloc[0]
    vals = [float(r[c]) for c in NUM_COLS]
    vals += [1.0 if int(r["Ethnicity"]) == i else 0.0 for i in range(4)]
    vals += [1.0 if int(r["EducationLevel"]) == i else 0.0 for i in range(4)]
    vals += [float(r[c]) for c in BIN_COLS]
    dmat = xgb.DMatrix(np.array([vals], dtype=np.float32), feature_names=model.feature_names)
    return float(model.predict(dmat)[0])


# ============================================================
# Session state & input defaults
# ============================================================
if "history" not in st.session_state:
    st.session_state.history = []

# Widget defaults (close to dataset medians)
DEFAULTS = {
    "age": 75, "gender": "Female", "ethnicity": "Caucasian", "education": "High School",
    "bmi": 27.8, "smoking": "No", "alcohol": 10.0, "activity": 4.8, "diet": 5.0, "sleep": 7.1,
    "family": "No", "cardio": "No", "diabetes": "No", "depression": "No",
    "head_injury": "No", "hypertension": "No",
    "sbp": 134, "dbp": 90, "chol_total": 225.0, "ldl": 124.0, "hdl": 59.0, "tg": 228.0,
    "mmse": 15.0, "functional": 5.0, "adl": 5.0,
    "memory": "No", "behavioral": "No", "confusion": "No", "disorientation": "No",
    "personality": "No", "difficulty": "No", "forgetful": "No",
}

# Illustrative presets (not real patients) to try the app quickly
PRESET_LOW = {**DEFAULTS, "age": 68, "mmse": 27.0, "functional": 8.5, "adl": 8.5,
              "activity": 7.0, "diet": 7.5, "sleep": 8.0}
PRESET_HIGH = {**DEFAULTS, "age": 82, "mmse": 6.0, "functional": 2.0, "adl": 2.0,
               "memory": "Yes", "behavioral": "Yes", "confusion": "Yes",
               "forgetful": "Yes", "family": "Yes"}

for _k, _v in DEFAULTS.items():
    st.session_state.setdefault(_k, _v)


def apply_preset(values):
    for k, v in values.items():
        st.session_state[k] = v


# ============================================================
# Sidebar
# ============================================================
with st.sidebar:
    st.markdown("## Alzheimer's Prediction")
    st.caption("Clinical, lifestyle & cognitive screening model")
    st.divider()

    st.markdown("### 🔮 Prediction model")
    st.write(f"**{model_name}**")
    st.caption(f"Decision threshold: {threshold:.2f}")
    st.divider()

    st.markdown("### 🧰 Technology")
    for item in ["Python", "Pandas", "Scikit-learn", "XGBoost", "GridSearchCV", "Streamlit"]:
        st.markdown(f"<span class='pill'>{item}</span>", unsafe_allow_html=True)
    st.divider()

    st.markdown("### 📌 Project")
    st.write("**Task:** Binary classification")
    st.write("**Target:** Diagnosis (0 = No, 1 = Alzheimer's)")
    st.write("**Features:** 32 clinical inputs")

    st.divider()
    st.markdown(
        "<div class='disclaimer'>⚠️ Educational project. This tool is not a medical device and "
        "must not be used for diagnosis. Consult a qualified clinician.</div>",
        unsafe_allow_html=True,
    )


# ============================================================
# Hero
# ============================================================
st.markdown(
    """
    <div class="hero">
        <h1>Alzheimer's Disease Prediction</h1>
        <p>Estimate the likelihood of an Alzheimer's diagnosis from clinical, lifestyle and cognitive
        features using a tuned XGBoost pipeline.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

m = st.columns(5)
m[0].metric("🤖 Model", model_name)
m[1].metric("🎯 Test F1", f"{FINAL_TEST['F1-Score'] * 100:.2f}%")
m[2].metric("📈 Test Accuracy", f"{FINAL_TEST['Accuracy'] * 100:.2f}%")
m[3].metric("🧪 ROC-AUC", f"{FINAL_TEST['ROC-AUC'] * 100:.2f}%")
m[4].metric("🧬 Features", "32")

st.divider()


# ============================================================
# Tabs
# ============================================================
tab_predict, tab_lab, tab_eda, tab_hist, tab_method, tab_about = st.tabs(
    ["🔮 Predict", "📊 Model Lab", "📈 EDA Dashboard", "📜 History", "🔬 Methodology", "ℹ️ About"]
)


# ============================================================
# Predict
# ============================================================
with tab_predict:
    left, right = st.columns([1.7, 1], gap="large")

    with left:
        st.subheader("Patient information")
        p1, p2, _ = st.columns([1, 1, 2])
        p1.button("Load low-risk example", on_click=apply_preset, args=(PRESET_LOW,), use_container_width=True)
        p2.button("Load high-risk example", on_click=apply_preset, args=(PRESET_HIGH,), use_container_width=True)
        st.caption("Examples are illustrative inputs only, not real patients.")

        with st.expander("👤 Demographics", expanded=True):
            c1, c2 = st.columns(2)
            c1.slider("Age (years)", 60, 90, key="age")
            c2.selectbox("Gender", list(GENDER), key="gender")
            c1.selectbox("Ethnicity", list(ETHNICITY), key="ethnicity")
            c2.selectbox("Education level", list(EDUCATION), key="education")

        with st.expander("🏃 Lifestyle", expanded=True):
            c1, c2 = st.columns(2)
            c1.number_input("BMI", 15.0, 40.0, step=0.1, key="bmi")
            c2.selectbox("Smoking", list(YES_NO), key="smoking")
            c1.slider("Alcohol consumption (units/week)", 0.0, 20.0, step=0.1, key="alcohol")
            c2.slider("Physical activity (hours/week)", 0.0, 10.0, step=0.1, key="activity")
            c1.slider("Diet quality (0-10)", 0.0, 10.0, step=0.1, key="diet")
            c2.slider("Sleep quality (4-10)", 4.0, 10.0, step=0.1, key="sleep")

        with st.expander("🩺 Medical history", expanded=False):
            c1, c2, c3 = st.columns(3)
            c1.selectbox("Family history of Alzheimer's", list(YES_NO), key="family")
            c2.selectbox("Cardiovascular disease", list(YES_NO), key="cardio")
            c3.selectbox("Diabetes", list(YES_NO), key="diabetes")
            c1.selectbox("Depression", list(YES_NO), key="depression")
            c2.selectbox("Head injury", list(YES_NO), key="head_injury")
            c3.selectbox("Hypertension", list(YES_NO), key="hypertension")

        with st.expander("🧪 Vitals & lab results", expanded=False):
            c1, c2 = st.columns(2)
            c1.slider("Systolic BP (mmHg)", 90, 180, key="sbp")
            c2.slider("Diastolic BP (mmHg)", 60, 120, key="dbp")
            c1.slider("Total cholesterol (mg/dL)", 150.0, 300.0, step=0.1, key="chol_total")
            c2.slider("LDL cholesterol (mg/dL)", 50.0, 200.0, step=0.1, key="ldl")
            c1.slider("HDL cholesterol (mg/dL)", 20.0, 100.0, step=0.1, key="hdl")
            c2.slider("Triglycerides (mg/dL)", 50.0, 400.0, step=0.1, key="tg")

        with st.expander("🧠 Cognitive & functional assessment", expanded=True):
            c1, c2, c3 = st.columns(3)
            c1.slider("MMSE score (0-30)", 0.0, 30.0, step=0.1, key="mmse",
                      help="Mini-Mental State Examination. Lower scores indicate greater cognitive impairment.")
            c2.slider("Functional assessment (0-10)", 0.0, 10.0, step=0.1, key="functional",
                      help="Lower scores indicate greater functional impairment.")
            c3.slider("ADL score (0-10)", 0.0, 10.0, step=0.1, key="adl",
                      help="Activities of Daily Living. Lower scores indicate greater impairment.")

        with st.expander("⚠️ Symptoms", expanded=True):
            c1, c2, c3, c4 = st.columns(4)
            c1.selectbox("Memory complaints", list(YES_NO), key="memory")
            c2.selectbox("Behavioral problems", list(YES_NO), key="behavioral")
            c3.selectbox("Confusion", list(YES_NO), key="confusion")
            c4.selectbox("Disorientation", list(YES_NO), key="disorientation")
            c1.selectbox("Personality changes", list(YES_NO), key="personality")
            c2.selectbox("Difficulty completing tasks", list(YES_NO), key="difficulty")
            c3.selectbox("Forgetfulness", list(YES_NO), key="forgetful")

        predict_clicked = st.button("🚀 Predict Alzheimer's Risk", type="primary", use_container_width=True)

    # ---- Build the input row in the exact training schema ----
    def build_input():
        s = st.session_state
        row = {
            "Age": s.age,
            "Gender": GENDER[s.gender],
            "Ethnicity": ETHNICITY[s.ethnicity],
            "EducationLevel": EDUCATION[s.education],
            "BMI": s.bmi,
            "Smoking": YES_NO[s.smoking],
            "AlcoholConsumption": s.alcohol,
            "PhysicalActivity": s.activity,
            "DietQuality": s.diet,
            "SleepQuality": s.sleep,
            "FamilyHistoryAlzheimers": YES_NO[s.family],
            "CardiovascularDisease": YES_NO[s.cardio],
            "Diabetes": YES_NO[s.diabetes],
            "Depression": YES_NO[s.depression],
            "HeadInjury": YES_NO[s.head_injury],
            "Hypertension": YES_NO[s.hypertension],
            "SystolicBP": s.sbp,
            "DiastolicBP": s.dbp,
            "CholesterolTotal": s.chol_total,
            "CholesterolLDL": s.ldl,
            "CholesterolHDL": s.hdl,
            "CholesterolTriglycerides": s.tg,
            "MMSE": s.mmse,
            "FunctionalAssessment": s.functional,
            "MemoryComplaints": YES_NO[s.memory],
            "BehavioralProblems": YES_NO[s.behavioral],
            "ADL": s.adl,
            "Confusion": YES_NO[s.confusion],
            "Disorientation": YES_NO[s.disorientation],
            "PersonalityChanges": YES_NO[s.personality],
            "DifficultyCompletingTasks": YES_NO[s.difficulty],
            "Forgetfulness": YES_NO[s.forgetful],
        }
        return pd.DataFrame([row], columns=FEATURE_COLUMNS)

    with right:
        st.subheader("Result")

        if predict_clicked:
            X_input = build_input()
            try:
                prob = predict_probability(X_input)
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
                st.stop()

            is_positive = prob >= threshold
            if is_positive:
                css, emoji, label = "high", "🔴", "Alzheimer's likely"
                message = "Higher risk of Alzheimer's disease"
            else:
                css, emoji, label = "low", "🟢", "Alzheimer's unlikely"
                message = "Lower risk of Alzheimer's disease"

            st.markdown(
                f"""
                <div class="result-card {css}">
                    <div class="result-label">{emoji} {label}</div>
                    <div class="result-sub">{message}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                f"""
                <div class="model-info-card">
                    <div class="model-info-label">Predicted probability</div>
                    <div class="model-info-value">{prob * 100:.1f}%</div>
                </div>
                <div class="model-info-card">
                    <div class="model-info-label">Decision threshold</div>
                    <div class="model-info-value">{threshold * 100:.0f}%</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(min(max(prob, 0.0), 1.0))
            st.caption("The model flags a patient as Alzheimer's-positive when the probability meets the threshold.")

            st.session_state.history.insert(
                0,
                {
                    "Age": st.session_state.age,
                    "Gender": st.session_state.gender,
                    "MMSE": st.session_state.mmse,
                    "ADL": st.session_state.adl,
                    "Functional": st.session_state.functional,
                    "Memory complaints": st.session_state.memory,
                    "Probability": f"{prob * 100:.1f}%",
                    "Prediction": "Alzheimer's" if is_positive else "No Alzheimer's",
                },
            )

            with st.expander("View model input"):
                st.dataframe(X_input.T.rename(columns={0: "Value"}), width="stretch")
        else:
            st.info("Fill in the patient information and click **Predict Alzheimer's Risk**.")

        st.markdown(
            "<div class='disclaimer'>⚠️ This prediction is for learning and demonstration only. "
            "It is not a clinical diagnosis.</div>",
            unsafe_allow_html=True,
        )

        st.subheader("How it works")
        st.markdown(
            """
            **1. Input** – clinical, lifestyle and cognitive values.

            **2. Preprocessing** – one-hot encoding of Ethnicity and EducationLevel; other
            features pass through (tree-based model, so no scaling needed).

            **3. XGBoost** – outputs the probability of Alzheimer's.

            **4. Threshold** – probability is compared to the validation-tuned threshold.
            """
        )


# ============================================================
# Model Lab
# ============================================================
with tab_lab:
    st.subheader("📊 Model Lab")
    st.write("Eight classifiers were compared with 5-fold stratified cross-validation; the top three were tuned with GridSearchCV.")

    st.markdown("### Baseline comparison (5-fold CV)")
    show = BASELINE_RESULTS.copy()
    for col in show.columns[1:]:
        show[col] = (show[col] * 100).round(2).astype(str) + "%"
    st.dataframe(show, width="stretch", hide_index=True)

    st.bar_chart(BASELINE_RESULTS.set_index("Model")[["F1", "ROC-AUC", "PR-AUC"]] * 100)

    st.markdown("### Hyperparameter tuning (top 3 by F1)")
    tuned = TUNED_RESULTS.copy()
    tuned["Best CV F1 (after tuning)"] = (tuned["Best CV F1 (after tuning)"] * 100).round(2).astype(str) + "%"
    st.dataframe(tuned, width="stretch", hide_index=True)

    st.markdown("### Final hold-out test performance")
    st.caption(f"{model_name} · threshold {threshold:.2f} · 430 test patients")
    cols = st.columns(len(FINAL_TEST))
    for col, (name, val) in zip(cols, FINAL_TEST.items()):
        col.metric(name, f"{val * 100:.2f}%")

    if importance_df is not None:
        st.markdown("### 🔑 Top 15 feature importances")
        top = importance_df.head(15).set_index("Feature")
        st.bar_chart(top)

    st.success("XGBoost achieved the best cross-validated F1-score and was selected as the final model.")


# ============================================================
# EDA Dashboard
# ============================================================
with tab_eda:
    st.subheader("📈 EDA Dashboard")

    if dataset is None:
        st.warning(
            "EDA is unavailable because alzheimers_disease_data.csv was not found next to app.py. "
            "Add the dataset file to enable this tab."
        )
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Patients", f"{len(dataset):,}")
        c2.metric("Columns", f"{len(dataset.columns):,}")
        c3.metric("Duplicates", f"{int(dataset.duplicated().sum()):,}")

        st.divider()
        l, r = st.columns(2, gap="large")

        with l:
            st.markdown("### 🎯 Diagnosis distribution")
            if "Diagnosis" in dataset.columns:
                dist = dataset["Diagnosis"].map({0: "No Alzheimer's", 1: "Alzheimer's"}).value_counts()
                st.bar_chart(dist, height=300)
                pct = (dist / dist.sum() * 100).round(2)
                st.dataframe(pd.DataFrame({"Patients": dist, "Percentage": pct}), width="stretch")

        with r:
            st.markdown("### 📋 Dataset information")
            st.markdown(
                f"""
                <div class="card" style="min-height:300px;">
                    <div style="font-size:.92rem; line-height:2;">
                        <b>Rows:</b> {len(dataset):,}<br>
                        <b>Columns:</b> {len(dataset.columns):,}<br>
                        <b>Target:</b> Diagnosis<br>
                        <b>Missing values:</b> {int(dataset.isna().sum().sum()):,}<br>
                        <b>Dropped columns:</b> PatientID, DoctorInCharge
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.divider()
        st.markdown("### 🔗 Correlation with Diagnosis")
        numeric = dataset.select_dtypes("number").drop(columns=["PatientID"], errors="ignore")
        if "Diagnosis" in numeric.columns:
            corr = numeric.corr()["Diagnosis"].drop("Diagnosis").sort_values()
            st.bar_chart(corr)

        st.markdown("### 📊 Feature by diagnosis")
        num_cols = [c for c in numeric.columns if c != "Diagnosis"]
        chosen = st.selectbox("Select a feature", num_cols, index=num_cols.index("MMSE") if "MMSE" in num_cols else 0)
        if chosen and "Diagnosis" in dataset.columns:
            grp = dataset.groupby("Diagnosis")[chosen].mean().rename(index={0: "No Alzheimer's", 1: "Alzheimer's"})
            st.bar_chart(grp)
            st.caption(f"Average {chosen} for each diagnosis group.")

        with st.expander("🔎 View sample data"):
            st.dataframe(dataset.drop(columns=["PatientID", "DoctorInCharge"], errors="ignore").head(10),
                         width="stretch", height=360, hide_index=True)


# ============================================================
# History
# ============================================================
with tab_hist:
    st.subheader("📜 Current-session prediction history")

    if st.session_state.history:
        st.dataframe(pd.DataFrame(st.session_state.history), width="stretch", hide_index=True)
        if st.button("Clear prediction history"):
            st.session_state.history = []
            st.rerun()
    else:
        st.info("Your prediction history will appear here after you run predictions.")


# ============================================================
# Methodology
# ============================================================
with tab_method:
    st.subheader("🔬 End-to-end methodology")

    steps = [
        ("01", "Data", "2,149 patient records, 35 columns (clinical, lifestyle, cognitive)"),
        ("02", "Cleaning", "Dropped PatientID and DoctorInCharge; no missing values or duplicates found"),
        ("03", "EDA", "Class balance 64.6% / 35.4%; MMSE, ADL, FunctionalAssessment, MemoryComplaints most associated with diagnosis"),
        ("04", "Train-Test Split", "80:20 stratified split (1,719 / 430); validation set carved from training data"),
        ("05", "Preprocessing", "ColumnTransformer inside each pipeline: OneHotEncoder for nominal features; MinMaxScaler only for scale-sensitive models"),
        ("06", "Model Selection", "8 classifiers compared with 5-fold stratified CV; top 3 tuned with GridSearchCV (F1)"),
        ("07", "Threshold Tuning", f"Probability threshold chosen on validation F1 → {threshold:.2f}"),
        ("08", "Final Evaluation", "Retrained on full training set; evaluated once on untouched test set"),
        ("09", "Deployment", "Interactive Streamlit application"),
    ]
    for number, title, description in steps:
        st.markdown(f"**{number} · {title}**  ")
        st.caption(description)

    st.subheader("Pipeline")
    st.code(
        "Patient Inputs (32 features)\n"
        "      ↓\n"
        "ColumnTransformer (One-Hot for Ethnicity, EducationLevel)\n"
        "      ↓\n"
        "XGBoost Classifier\n"
        "      ↓\n"
        "Probability of Alzheimer's\n"
        "      ↓\n"
        f"Threshold ({threshold:.2f})\n"
        "      ↓\n"
        "Prediction"
    )


# ============================================================
# About
# ============================================================
with tab_about:
    st.subheader("ℹ️ About this project")
    st.write(
        "Alzheimer's Disease Prediction is a machine-learning project that classifies whether a patient is "
        "likely to have Alzheimer's disease from clinical, lifestyle and cognitive features. "
        "The app provides interactive XGBoost-based prediction with a validation-tuned decision threshold."
    )

    st.subheader("🎯 Objective")
    st.write(
        "Build a high-performing binary classifier and identify the factors most strongly associated "
        "with an Alzheimer's diagnosis, such as functional assessment, daily-living ability, memory "
        "complaints and MMSE score."
    )

    st.subheader("📌 Deployment note")
    st.write(
        "The app loads the trained XGBoost model (saved as JSON) and rebuilds the same 38 input features "
        "(one-hot encoding for Ethnicity and EducationLevel) that the notebook pipeline used."
    )

    st.markdown(
        "<div class='disclaimer'>⚠️ This project is for educational purposes only and is not a substitute "
        "for professional medical advice, diagnosis or treatment.</div>",
        unsafe_allow_html=True,
    )


st.markdown(
    '<div class="footer">Alzheimer\'s Disease Prediction · Data Science Project</div>',
    unsafe_allow_html=True,
)
