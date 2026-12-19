import pandas as pd
import streamlit as st
from ucimlrepo import fetch_ucirepo
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Heart risk check", page_icon="❤️", layout="centered")

CAT_COLS = ["cp", "restecg", "slope", "thal"]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;700;800&family=DM+Sans:wght@400;500;700&display=swap');
:root { --ink:#14213D; --muted:#5B6478; --bg:#F4F6FB; --card:#FFFFFF; --line:#DDE2EE;
        --risk:#D7263D; --ok:#1B998B; --accent:#14213D; }
html, body, [data-testid="stAppViewContainer"] { background: var(--bg); font-family:'DM Sans',sans-serif; color:var(--ink); }
[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 820px; padding-top: 2rem; }
h1, h2, h3 { font-family:'Bricolage Grotesque',sans-serif !important; color: var(--ink); letter-spacing:-0.02em; }
.hero { background: var(--ink); color:#fff; border-radius:20px; padding:28px 30px 8px; margin-bottom:22px; }
.hero h1 { color:#fff !important; font-size:2.3rem; margin:0 0 6px; font-weight:800; }
.hero p { color:#B9C2DA; max-width:520px; margin:0 0 6px; font-size:1.02rem; line-height:1.5; }
.ecg { width:100%; height:70px; display:block; }
.ecg polyline { fill:none; stroke:#FF5C70; stroke-width:2.5; stroke-linecap:round; stroke-linejoin:round;
                stroke-dasharray:1; stroke-dashoffset:1; animation: draw 2.4s ease-out forwards; }
@keyframes draw { to { stroke-dashoffset:0; } }
@media (prefers-reduced-motion: reduce) { .ecg polyline { animation:none; stroke-dashoffset:0; } }
[data-testid="stVerticalBlockBorderWrapper"] { background: var(--card); border:1px solid var(--line) !important; border-radius:16px !important; }
.sec-title { font-family:'Bricolage Grotesque',sans-serif; font-weight:700; font-size:1.2rem; margin:2px 0 2px; }
.sec-sub { color:var(--muted); font-size:.92rem; margin-bottom:10px; }
.stButton > button { background: var(--risk); color:#fff; border:0; border-radius:12px; padding:.75rem 1.4rem;
                     font-weight:700; font-size:1.05rem; width:100%; }
.stButton > button:hover { background:#B81D31; color:#fff; border:0; }
.stButton > button:focus-visible { outline:3px solid #14213D; outline-offset:2px; }
.result { display:flex; gap:24px; align-items:center; background:var(--card); border:1px solid var(--line);
          border-radius:16px; padding:22px 26px; margin-top:18px; }
.result h3 { margin:0 0 4px; font-size:1.5rem; }
.result p { margin:0; color:var(--muted); line-height:1.5; }
.fine { color:var(--muted); font-size:.85rem; margin-top:8px; }
.stTabs [data-baseweb="tab"] { font-weight:700; }
.stApp, [data-testid="stAppViewContainer"] { color-scheme: light; }
[data-testid="stWidgetLabel"] p, label, .stMarkdown p, .stMarkdown li { color: #14213D !important; }
.sec-sub { color:#5B6478 !important; }
.hero p { color:#B9C2DA !important; }
.result p { color:#5B6478 !important; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource
def train():
    heart = fetch_ucirepo(id=45)
    df = heart.data.features.join(heart.data.targets).dropna()
    X = pd.get_dummies(df.drop(columns="num"), columns=CAT_COLS)
    y = (df["num"] > 0).astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(random_state=42).fit(X_tr, y_tr)
    acc = model.score(X_te, y_te)
    top5 = pd.Series(model.feature_importances_, index=X.columns).nlargest(5)
    return model, list(X.columns), acc, len(df), top5


model, columns, acc, n_patients, top5 = train()

st.markdown("""
<div class="hero">
  <h1>Heart disease risk check</h1>
  <p>Enter details from a checkup and a stress test. A random forest trained on real patient records estimates the risk.</p>
  <svg class="ecg" viewBox="0 0 400 70" preserveAspectRatio="none" aria-hidden="true">
    <polyline pathLength="1" points="0,38 70,38 84,38 94,22 104,38 130,38 146,38 156,64 168,4 180,56 192,38 240,38 258,38 270,26 284,38 400,38"/>
  </svg>
</div>
""", unsafe_allow_html=True)

tab_predict, tab_model = st.tabs(["Check risk", "About the model"])

with tab_predict:
    with st.container(border=True):
        st.markdown('<div class="sec-title">About the patient</div><div class="sec-sub">Basic details and blood work</div>', unsafe_allow_html=True)
        a, b = st.columns(2)
        with a:
            age = st.number_input("Age", 20, 90, 50)
            cp = st.selectbox("Chest pain type", [1, 2, 3, 4],
                              format_func=lambda v: {1: "Typical angina", 2: "Atypical angina",
                                                     3: "Non-anginal pain", 4: "No symptoms"}[v])
            chol = st.number_input("Cholesterol (mg/dl)", 100, 600, 240)
        with b:
            sex = st.selectbox("Sex", [1, 0], format_func=lambda v: "Male" if v else "Female")
            trestbps = st.number_input("Resting blood pressure (mm Hg)", 80, 220, 120)
            fbs = st.selectbox("Fasting blood sugar above 120 mg/dl", [0, 1],
                               format_func=lambda v: "Yes" if v else "No")

    with st.container(border=True):
        st.markdown('<div class="sec-title">ECG and stress test</div><div class="sec-sub">Readings from the heart tests</div>', unsafe_allow_html=True)
        c, d = st.columns(2)
        with c:
            restecg = st.selectbox("Resting ECG", [0, 1, 2],
                                   format_func=lambda v: {0: "Normal", 1: "ST-T abnormality", 2: "Thickened left ventricle"}[v])
            thalach = st.number_input("Highest heart rate reached", 60, 220, 150)
            oldpeak = st.number_input("ST depression (oldpeak)", 0.0, 7.0, 1.0, step=0.1)
            exang = st.selectbox("Chest pain during exercise", [0, 1],
                                 format_func=lambda v: "Yes" if v else "No")
        with d:
            slope = st.selectbox("Slope of peak exercise ST", [1, 2, 3],
                                 format_func=lambda v: {1: "Upsloping", 2: "Flat", 3: "Downsloping"}[v])
            ca = st.selectbox("Major vessels colored by scan", [0, 1, 2, 3])
            thal = st.selectbox("Thalassemia result", [3, 6, 7],
                                format_func=lambda v: {3: "Normal", 6: "Fixed defect", 7: "Reversible defect"}[v])

    if st.button("Check risk"):
        row = pd.DataFrame([{
            "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
            "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
            "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal,
        }])
        row = pd.get_dummies(row, columns=CAT_COLS).reindex(columns=columns, fill_value=0).astype(float)
        p = float(model.predict_proba(row)[0][1])
        high = p >= 0.5
        color = "#D7263D" if high else "#1B998B"
        title = "Higher risk pattern" if high else "Lower risk pattern"
        text = ("These readings look similar to patients who had heart disease." if high
                else "These readings look similar to patients without heart disease.")
        circ = 339.29
        st.markdown(f"""
        <div class="result">
          <svg width="130" height="130" viewBox="0 0 130 130" role="img" aria-label="{p:.0%} probability">
            <circle cx="65" cy="65" r="54" fill="none" stroke="#E6EAF3" stroke-width="12"/>
            <circle cx="65" cy="65" r="54" fill="none" stroke="{color}" stroke-width="12" stroke-linecap="round"
                    stroke-dasharray="{circ}" stroke-dashoffset="{circ * (1 - p):.1f}" transform="rotate(-90 65 65)"/>
            <text x="65" y="73" text-anchor="middle" font-size="26" font-weight="800" fill="{color}"
                  font-family="Bricolage Grotesque, sans-serif">{p:.0%}</text>
          </svg>
          <div>
            <h3 style="color:{color}">{title}</h3>
            <p>{text}</p>
            <p class="fine">Class project, not medical advice. See a doctor for real concerns.</p>
          </div>
        </div>
        """, unsafe_allow_html=True)

with tab_model:
    m1, m2, m3 = st.columns(3)
    m1.metric("Test accuracy", f"{acc:.1%}")
    m2.metric("Patients used", n_patients)
    m3.metric("Details per patient", 13)
    st.markdown("### What the model relies on most")
    st.bar_chart(top5.sort_values(), horizontal=True, color="#D7263D")
    st.markdown(
        "**ca** is the number of blocked major vessels, **thalach** is the highest heart rate in a stress test, "
        "**oldpeak** is the ECG change during exercise, and **age** and **chol** are classic risk factors. "
        "Doctors check these same things."
    )
    st.caption("Data: UCI Heart Disease dataset (ID 45), Random Forest, 80/20 train-test split.")
