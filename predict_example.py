import json

import joblib
import pandas as pd

from src.validation import validate_patient

model = joblib.load("model/heart_logreg.joblib")
card = json.load(open("model/model_card.json", encoding="utf-8"))

# Ornek hasta (UCI kodlamasi: cp 1-4, ca 0-3, thal 3/6/7, slope 1-3 ...)
raw = {"age": 60, "trestbps": 140, "chol": 250, "thalach": 120, "oldpeak": 2.0,
       "sex": 1, "cp": 4, "fbs": 0, "restecg": 2, "exang": 1, "slope": 2, "ca": 2, "thal": 7}
clean, warns = validate_patient(raw)           # gecersiz kodlarda ValidationError firlatir
for w in warns:
    print("UYARI:", w)
patient = pd.DataFrame([clean])[card["features"]]

p = model.predict_proba(patient)[0, 1]
print(f"Hastalik olasiligi: {p:.2f}")
for name, t in card["thresholds"].items():
    print(f"  {name} (esik {t['threshold']}): {'RISKLI' if p >= t['threshold'] else 'dusuk risk'}")
print("\n" + card["warning"])
