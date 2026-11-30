"""Sprint 2: XGBoost (nested CV), isotonic vs sigmoid kalibrasyon (ayri veride), tum model ciftleri icin duzeltilmis t-testi.
Ciktilar: results/models.csv, results/calibration_methods.csv, results/model_comparison.csv, figures/8_calibration_methods.png"""
import itertools

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.data import load_cleveland
from src.evaluation import boot_ci, corrected_ttest, ece, oof_proba, paired_fold_scores, save_csv
from src.preprocessing import make_logreg, make_pre, make_rf, make_xgb

X, y_s = load_cleveland()
y = y_s.values

# ---- 1) XGBoost nested CV (LogReg/RF ile ayni protokol: ic 3-kat tuning, dis 5-kat x 3 tekrar) ----
xgb_grid = {"clf__max_depth": [1, 2, 3], "clf__n_estimators": [100, 300], "clf__learning_rate": [0.03, 0.1]}
gs = GridSearchCV(make_xgb(), xgb_grid, cv=StratifiedKFold(3, shuffle=True, random_state=1), scoring="roc_auc", n_jobs=-1)
aucs = []
for rep in range(3):
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=100 + rep).split(X, y):
        g = clone(gs).fit(X.iloc[tr], y[tr])
        aucs.append(roc_auc_score(y[te], g.predict_proba(X.iloc[te])[:, 1]))
gs.fit(X, y)
print("XGBoost nested AUC", round(np.mean(aucs), 3), "+/-", round(np.std(aucs), 3), gs.best_params_)
best_xgb = gs.best_estimator_

# ---- 2) Model tablosu (OOF + bootstrap CI) ----
models = {"LogReg (C=0.1)": make_logreg(), "RandomForest": make_rf(), "XGBoost (tuned)": best_xgb,
          "SVC (rbf)": Pipeline([("pre", make_pre()), ("clf", CalibratedClassifierCV(SVC(C=3, gamma=0.01), method="sigmoid", ensemble=False, cv=5))])}
rows, oof = [], {}
for k, m in models.items():
    p = oof_proba(m, X, y)
    oof[k] = p
    lo, hi = boot_ci(y, p, roc_auc_score)
    rows.append({"model": k, "auc": roc_auc_score(y, p), "ci_lo": lo, "ci_hi": hi, "brier": brier_score_loss(y, p),
                 "log_loss": log_loss(y, p), "ece": ece(y, p)})
rows.append({"model": "XGBoost nested-CV AUC", "auc": np.mean(aucs)})
save_csv(pd.DataFrame(rows).round(4), "models.csv")
print(pd.DataFrame(rows).round(3).to_string(index=False))

# ---- 3) Tum model ciftleri: duzeltilmis t-testi + Holm duzeltmesi ----
sc = paired_fold_scores(models, X, y_s)
pairs, res = list(itertools.combinations(models, 2)), []
for a, b in pairs:
    d = sc[a] - sc[b]
    t, p = corrected_ttest(d, 242, 61)
    res.append({"A": a, "B": b, "auc_fark": d.mean(), "t": t, "p": p})
order = np.argsort([r["p"] for r in res])
m_ = len(res)
prev = 0
for rank, i in enumerate(order):
    adj = min(1.0, max(prev, (m_ - rank) * res[i]["p"]))
    res[i]["p_holm"] = adj; prev = adj
cmp_df = pd.DataFrame(res)
save_csv(cmp_df.round(4), "model_comparison.csv")
print("\n", cmp_df.round(4).to_string(index=False))

# ---- 4) Kalibrasyon: ham vs sigmoid vs isotonic; kalibrator ayri (ic) veride, degerlendirme dis testte ----
cal_rows, cal_p = [], {}
for name, base in [("LogReg", make_logreg()), ("RandomForest", make_rf()), ("XGBoost", best_xgb)]:
    for method in ["ham", "sigmoid", "isotonic"]:
        ps, ys = [], []
        for rep in range(3):
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=300 + rep).split(X, y):
                m = clone(base) if method == "ham" else CalibratedClassifierCV(clone(base), method=method, cv=5)
                m.fit(X.iloc[tr], y[tr])
                ps.append(m.predict_proba(X.iloc[te])[:, 1]); ys.append(y[te])
        p_, y_ = np.concatenate(ps), np.concatenate(ys)
        cal_p[(name, method)] = (p_, y_)
        cal_rows.append({"model": name, "kalibrasyon": method, "brier": brier_score_loss(y_, p_),
                         "log_loss": log_loss(y_, np.clip(p_, 1e-6, 1 - 1e-6)), "ece": ece(y_, p_), "auc": roc_auc_score(y_, p_)})
cal = pd.DataFrame(cal_rows)
save_csv(cal.round(4), "calibration_methods.csv")
print("\n", cal.round(4).to_string(index=False))

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
for ax, name in zip(axes, ["LogReg", "RandomForest", "XGBoost"]):
    for method, c in [("ham", "#2c3e50"), ("sigmoid", "#e67e22"), ("isotonic", "#27ae60")]:
        p_, y_ = cal_p[(name, method)]
        fr, mp = calibration_curve(y_, p_, n_bins=8, strategy="quantile")
        ax.plot(mp, fr, "o-", color=c, label=method)
    ax.plot([0, 1], [0, 1], "k--", lw=1); ax.set_title(name); ax.set_xlabel("tahmin"); ax.legend()
axes[0].set_ylabel("gozlenen oran")
plt.tight_layout(); plt.savefig("figures/8_calibration_methods.png", dpi=120)
