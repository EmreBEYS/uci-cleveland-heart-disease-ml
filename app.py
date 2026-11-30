"""Streamlit demo: olasilik + iki esikte karar + SHAP aciklamasi. Calistir: streamlit run app.py"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

from src.data import FEATURES, load_cleveland
from src.validation import CATEGORICAL, NUMERIC, ValidationError, validate_patient

ROOT = Path(__file__).parent
st.set_page_config(page_title="Kalp Hastaligi Risk Demosu", page_icon="❤️")


@st.cache_resource
def load():
    model = joblib.load(ROOT / "model" / "heart_logreg.joblib")
    card = json.load(open(ROOT / "model" / "model_card.json", encoding="utf-8"))
    X, _ = load_cleveland()
    Xt = model.named_steps["pre"].transform(X)
    expl = shap.LinearExplainer(model.named_steps["clf"], Xt)
    return model, card, expl


model, card, expl = load()
st.title("Kalp hastaligi risk demosu")
st.error(card["warning"] + " Bu arac tibbi cihaz degildir; klinik karar icin kullanilamaz.")

LABELS = {
    "sex": {0: "Kadin", 1: "Erkek"}, "cp": {1: "Tipik anjina", 2: "Atipik anjina", 3: "Anjina disi agri", 4: "Asemptomatik"},
    "fbs": {0: "<=120 mg/dl", 1: ">120 mg/dl"}, "restecg": {0: "Normal", 1: "ST-T anomalisi", 2: "LV hipertrofisi"},
    "exang": {0: "Hayir", 1: "Evet"}, "slope": {1: "Yukari", 2: "Duz", 3: "Asagi"},
    "ca": {0: "0", 1: "1", 2: "2", 3: "3"}, "thal": {3: "Normal", 6: "Sabit defekt", 7: "Geri donuslu defekt"},
}
DEFAULT = {"age": 55, "trestbps": 130, "chol": 240, "thalach": 150, "oldpeak": 1.0,
           "sex": 1, "cp": 3, "fbs": 0, "restecg": 0, "exang": 0, "slope": 2, "ca": 0, "thal": 3}

with st.form("patient"):
    c1, c2 = st.columns(2)
    inp = {}
    with c1:
        for k in NUMERIC:
            inp[k] = st.number_input(k, value=float(DEFAULT[k]), step=0.1 if k == "oldpeak" else 1.0)
    with c2:
        for k, codes in CATEGORICAL.items():
            codes = sorted(codes)
            inp[k] = st.selectbox(k, codes, index=codes.index(DEFAULT[k]), format_func=lambda c, k=k: f"{c} - {LABELS[k][c]}")
    go = st.form_submit_button("Hesapla")

if go or "shown" not in st.session_state:       # ilk acilista varsayilan hasta ile sonucu goster
    st.session_state["shown"] = True
    try:
        clean, warns = validate_patient(inp)
    except ValidationError as e:
        st.error(f"Gecersiz girdi: {e}")
        st.stop()
    for w in warns:
        st.warning(w)
    row = pd.DataFrame([clean])[FEATURES]
    p = float(model.predict_proba(row)[0, 1])
    st.metric("Tahmini hastalik olasiligi", f"{p:.0%}")
    for name, t in card["thresholds"].items():
        tag = "RISKLI" if p >= t["threshold"] else "dusuk risk"
        st.write(f"**{name}** (esik {t['threshold']}; nested duyarlilik {t['sensitivity_nested']}, ozgulluk {t['specificity_nested']}): {tag}")

    Xt = model.named_steps["pre"].transform(row)
    sv = np.asarray(expl.shap_values(Xt))[0]
    names = [n.split("__", 1)[1] for n in model.named_steps["pre"].get_feature_names_out()]
    top = pd.Series(sv, index=names).sort_values(key=abs).tail(8)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.barh(top.index, top.values, color=["#27ae60" if v < 0 else "#c0392b" for v in top.values])
    ax.set_xlabel("SHAP katkisi (log-odds); kirmizi = riski artirir")
    st.pyplot(fig)
