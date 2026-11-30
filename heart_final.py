"""Final modeli egitir ve kaydeder; esikleri nested sonuclarla model_card.json'a yazar."""
import json
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.data import FEATURES, load_cleveland
from src.evaluation import RESULTS, oof_proba, pick_threshold
from sklearn.metrics import roc_auc_score
from src.preprocessing import make_logreg

X, y_s = load_cleveland()
y = y_s.values
model = make_logreg()
oof = oof_proba(model, X, y)
t_screen = pick_threshold(y, oof, 0.90)       # tum veri OOF'undan secilen esik (sonuc: nested tabloda dogrulanir)

nested = pd.read_csv(RESULTS / "threshold_nested.csv").set_index("strateji")
by_sex = pd.read_csv(RESULTS / "threshold_by_sex.csv")
ext = pd.read_csv(RESULTS / "loso.csv").set_index("test_site")
cle_ext = pd.read_csv(RESULTS / "external_validation.csv")
cle_ext = cle_ext[cle_ext.ozellikler == "ortak 10 ozellik"].set_index("test_site")

def row(name, thr):
    r = nested.loc[name]
    return {"threshold": float(thr), "sensitivity_nested": round(float(r.duyarlilik), 3), "specificity_nested": round(float(r.ozgulluk), 3)}

model.fit(X, y)
joblib.dump(model, "model/heart_logreg.joblib")
card = {
    "model": "LogisticRegression(C=0.1, L2) + median/mode imputation + scaling + one-hot",
    "data": "UCI Cleveland, n=303, binary target (num>0)",
    "features": FEATURES,
    "cv_auc_oof": round(float(roc_auc_score(y, oof)), 3),
    "thresholds": {
        "balanced_0.50": row("sabit_0.50", 0.5),
        "screening_sens90": row("sens>=0.90 (nested)", t_screen),
    },
    "threshold_note": "Duyarlilik/ozgulluk degerleri nested CV'den (esik sadece ic dongude secildi), 5 tekrar x 5 kat ortalamasi.",
    "sex_gap_sens90": {
        r.cinsiyet: round(float(r.duyarlilik), 3)
        for r in by_sex[by_sex.strateji == "ortak esik sens>=0.90"].itertuples()
    },
    "external_auc_cleveland_trained_common10": {s: round(float(cle_ext.loc[s, "auc"]), 3) for s in ["hungarian", "va", "switzerland"]},
    "external_auc_leave_one_site_out": {s: round(float(ext.loc[s, "auc"]), 3) for s in ["hungarian", "va", "switzerland"]},
    "sklearn_version": sklearn.__version__,
    "warning": "Egitim/arastirma amaclidir, tibbi cihaz degildir. Baska populasyonlarda AUC belirgin dusuyor.",
}
with open("model/model_card.json", "w", encoding="utf-8") as f:
    json.dump(card, f, indent=2, ensure_ascii=False)

m2 = joblib.load("model/heart_logreg.joblib")
assert np.allclose(m2.predict_proba(X)[:, 1], model.predict_proba(X)[:, 1])
json.dump(card, sys.stdout, indent=2, ensure_ascii=False)
