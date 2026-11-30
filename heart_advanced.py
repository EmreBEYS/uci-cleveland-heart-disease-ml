"""CI, anlamlilik testi, kalibrasyon, esik/karar egrisi, cinsiyet alt grubu, hizli dis dogrulama.
Ciktilar: results/advanced.json, results/advanced_ci.csv, figures/6_advanced.png"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from src.data import COMMON_CAT, COMMON_NUM, load_cleveland, load_site
from src.evaluation import (THRESHOLDS, boot_ci, corrected_ttest, ece, oof_proba, paired_fold_scores,
                            save_csv, save_json, sens_spec)
from src.preprocessing import make_logreg, make_pre, make_rf

X, y_s = load_cleveland()
y = y_s.values
out = {}

print("=== 1) Baseline + bootstrap CI ===")
oof, rows = {}, []
for name, m in [("Dummy(prior)", DummyClassifier(strategy="prior")), ("LogReg", make_logreg()), ("RandomForest", make_rf())]:
    p = oof_proba(m, X, y)
    oof[name] = p
    lo, hi = boot_ci(y, p, roc_auc_score)
    rows.append({"model": name, "auc": roc_auc_score(y, p), "ci_lo": lo, "ci_hi": hi,
                 "brier": brier_score_loss(y, p), "ece": ece(y, p)})
    print(rows[-1])
save_csv(pd.DataFrame(rows).round(4), "advanced_ci.csv")

print("\n=== 2) LogReg vs RF: duzeltilmis tekrarli CV t-testi (5x5) ===")
sc = paired_fold_scores({"lr": make_logreg(), "rf": make_rf()}, X, y_s)
d = sc["lr"] - sc["rf"]
t, pval = corrected_ttest(d, n_train=int(len(y) * .8), n_test=int(len(y) * .2))
out["lr_vs_rf"] = {"mean_auc_diff": d.mean(), "t": t, "p": pval}
print(out["lr_vs_rf"])

print("\n=== 3) Kalibrasyon (sigmoid) ===")
lr_cal = Pipeline([("pre", make_pre()), ("clf", CalibratedClassifierCV(
    LogisticRegression(C=0.1, l1_ratio=0, max_iter=2000), method="sigmoid", cv=3))])
p_raw = oof["LogReg"]
p_cal = cross_val_predict(lr_cal, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42), method="predict_proba")[:, 1]
out["calibration"] = {n: {"brier": brier_score_loss(y, p), "ece": ece(y, p), "auc": roc_auc_score(y, p)}
                      for n, p in [("raw", p_raw), ("sigmoid", p_cal)]}
print(out["calibration"])

print("\n=== 4) Esik analizi (OOF, ayni veriden: iyimser; nested sonuc icin heart_threshold.py) ===")
sens = np.array([sens_spec(y, p_raw, t)[0] for t in THRESHOLDS])
spec = np.array([sens_spec(y, p_raw, t)[1] for t in THRESHOLDS])
out["thresholds_optimistic"] = {}
for target in (0.85, 0.90, 0.95):
    i = np.where(sens >= target)[0].max()
    out["thresholds_optimistic"][str(target)] = {"threshold": THRESHOLDS[i], "sens": sens[i], "spec": spec[i]}
i50 = int(np.argmin(abs(THRESHOLDS - 0.5)))
out["thresholds_optimistic"]["0.50"] = {"threshold": 0.5, "sens": sens[i50], "spec": spec[i50]}
print(out["thresholds_optimistic"])
nb = lambda t_: (((p_raw >= t_) & (y == 1)).sum() - ((p_raw >= t_) & (y == 0)).sum() * t_ / (1 - t_)) / len(y)
net = np.array([nb(t_) for t_ in THRESHOLDS])
treat_all = np.array([y.mean() - (1 - y.mean()) * t_ / (1 - t_) for t_ in THRESHOLDS])

print("\n=== 5) Cinsiyet alt grubu ===")
sex = X["sex"].values
out["sex"] = {}
for s, lab in [(1, "erkek"), (0, "kadin")]:
    m = sex == s
    lo, hi = boot_ci(y[m], p_raw[m], roc_auc_score)
    out["sex"][lab] = {"n": int(m.sum()), "prevalence": y[m].mean(), "auc": roc_auc_score(y[m], p_raw[m]),
                       "auc_ci": [lo, hi], "sens@0.5": sens_spec(y[m], p_raw[m], .5)[0]}
    print(lab, out["sex"][lab])

print("\n=== 6) Hizli dis dogrulama (adil karsilastirma: heart_external.py) ===")
ext, ext_rows = {}, []
for site in ["hungarian", "va", "switzerland"]:
    d_ = load_site(site)
    full = make_logreg().fit(X, y).predict_proba(d_[X.columns])[:, 1]
    cm = COMMON_NUM + COMMON_CAT
    red = make_logreg(COMMON_NUM, COMMON_CAT).fit(X[cm], y).predict_proba(d_[cm])[:, 1]
    ext[site] = (d_["target"].values, full, red)
    ext_rows.append({"site": site, "n": len(d_), "prevalence": d_["target"].mean(),
                     "auc_full": roc_auc_score(ext[site][0], full), "auc_common": roc_auc_score(ext[site][0], red)})
    print(ext_rows[-1])
save_csv(pd.DataFrame(ext_rows).round(4), "advanced_external.csv")
save_json(out, "advanced.json")

fig, ax = plt.subplots(2, 2, figsize=(13, 10))
for p, n_, c in [(p_raw, "ham", "#2c3e50"), (p_cal, "sigmoid", "#e67e22")]:
    fr, mp = calibration_curve(y, p, n_bins=8, strategy="quantile")
    ax[0, 0].plot(mp, fr, "o-", label=n_, color=c)
ax[0, 0].plot([0, 1], [0, 1], "k--", lw=1); ax[0, 0].set_title("Kalibrasyon egrisi (LogReg, OOF)")
ax[0, 0].set_xlabel("tahmin edilen olasilik"); ax[0, 0].set_ylabel("gozlenen hasta orani"); ax[0, 0].legend()
ax[0, 1].plot(THRESHOLDS, sens, label="Duyarlilik", color="#c0392b"); ax[0, 1].plot(THRESHOLDS, spec, label="Ozgulluk", color="#27ae60")
ax[0, 1].axvline(0.5, color="gray", ls=":"); ax[0, 1].set_title("Esige gore duyarlilik / ozgulluk"); ax[0, 1].set_xlabel("esik"); ax[0, 1].legend()
ax[1, 0].plot(THRESHOLDS, net, label="LogReg", color="#2c3e50"); ax[1, 0].plot(THRESHOLDS, treat_all, label="Herkesi tedavi et", color="gray")
ax[1, 0].axhline(0, color="k", lw=1, label="Kimseyi tedavi etme"); ax[1, 0].set_ylim(-0.1, 0.6)
ax[1, 0].set_title("Karar egrisi (net fayda)"); ax[1, 0].set_xlabel("esik olasiligi"); ax[1, 0].legend()
sites = list(ext); w = 0.35; xs = np.arange(len(sites))
ax[1, 1].bar(xs - w / 2, [r["auc_full"] for r in ext_rows], w, label="tum ozellikler (eksikler impute)", color="#8e44ad")
ax[1, 1].bar(xs + w / 2, [r["auc_common"] for r in ext_rows], w, label="ortak ozellikler (ca/thal/slope yok)", color="#16a085")
ax[1, 1].axhline(roc_auc_score(y, p_raw), color="k", ls="--", label="Cleveland CV AUC")
ax[1, 1].set_xticks(xs); ax[1, 1].set_xticklabels(sites); ax[1, 1].set_ylim(0.5, 1); ax[1, 1].legend(fontsize=8)
ax[1, 1].set_title("Dis dogrulama AUC")
plt.tight_layout(); plt.savefig("figures/6_advanced.png", dpi=120)
