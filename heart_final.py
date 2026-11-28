import json, os, sys
import numpy as np
import pandas as pd
import joblib
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
        "exang", "oldpeak", "slope", "ca", "thal", "num"]
NUM = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CAT = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]

df = pd.read_csv("data/raw/processed.cleveland.data", header=None, names=COLS, na_values="?")
y = (df["num"] > 0).astype(int)
X = df[NUM + CAT]

pre = ColumnTransformer([
    ("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), NUM),
    ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                      ("o", OneHotEncoder(handle_unknown="ignore"))]), CAT)])
model = Pipeline([("pre", pre), ("clf", LogisticRegression(C=0.1, max_iter=2000))])

# Esikler OOF tahminlerden secilir, sonra model tum veriyle egitilir
oof = cross_val_predict(model, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42), method="predict_proba")[:, 1]
thr = {}
for name, target in [("balanced_0.50", None), ("screening_sens90", 0.90)]:
    if target is None:
        t = 0.5
    else:
        t = max(x for x in np.linspace(0.05, 0.95, 91) if ((oof >= x) & (y == 1)).sum() / (y == 1).sum() >= target)
    sens = ((oof >= t) & (y == 1)).sum() / (y == 1).sum()
    spec = ((oof < t) & (y == 0)).sum() / (y == 0).sum()
    thr[name] = {"threshold": round(float(t), 2), "sensitivity_oof": round(float(sens), 3), "specificity_oof": round(float(spec), 3)}

model.fit(X, y)
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/heart_logreg.joblib")

card = {
    "model": "LogisticRegression(C=0.1, L2) + median/mode imputation + scaling + one-hot",
    "data": "UCI Cleveland, n=303, binary target (num>0)",
    "features": NUM + CAT,
    "cv_auc_oof": round(float(roc_auc_score(y, oof)), 3),
    "thresholds": thr,
    "external_auc_hungarian_va_switzerland": [0.896, 0.716, 0.753],
    "sklearn_version": sklearn.__version__,
    "warning": "Egitim/arastirma amaclidir, tibbi cihaz degildir. Baska populasyonlarda AUC belirgin dusuyor.",
}
json.dump(card, open("model/model_card.json", "w"), indent=2, ensure_ascii=False)

# Yeniden yukle ve dogrula
m2 = joblib.load("model/heart_logreg.joblib")
assert np.allclose(m2.predict_proba(X)[:, 1], model.predict_proba(X)[:, 1])
print(json.dumps(card, indent=2, ensure_ascii=False))
