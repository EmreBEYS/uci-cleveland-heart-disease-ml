"""Sprint 1: tum metrikler (CI), nested esik secimi, cinsiyete ozel esik, ozellik sadelestirme ve muhendisligi.
Ciktilar: results/metrics_logreg.csv, results/threshold_nested.csv, results/threshold_by_sex.csv,
          results/feature_sets.csv, results/sprint1.json, figures/7_threshold_sex.png"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.data import CAT, NUM, load_cleveland
from src.evaluation import (THRESHOLDS, boot_mean_ci, corrected_ttest, metric_table, oof_proba,
                            paired_fold_scores, pick_threshold, save_csv, save_json, sens_spec)
from src.preprocessing import make_logreg

X, y_s = load_cleveland()
y = y_s.values
sex = X["sex"].values
model = make_logreg()
sprint = {}

# ---- 1) Tum metrikler + CI (OOF, esik 0.5) ----
p = oof_proba(model, X, y)
mt = metric_table(y, p, 0.5)
rows = [{"metric": k, **v} for k, v in mt.items() if not k.startswith("_")]
save_csv(pd.DataFrame(rows).round(4), "metrics_logreg.csv")
print(pd.DataFrame(rows).round(3).to_string(index=False))

# ---- 2) Nested esik secimi ----
def youden(yy, pp):
    return max(THRESHOLDS, key=lambda t: sum(sens_spec(yy, pp, t)) - 1)

def nested_predictions(strategy, n_rep=5):
    """Dis katlarda tahmin; esik sadece ic dongu OOF'tan secilir. Dondurur: [(y_test, p_test, thr_per_row, sex_test)] her tekrar icin."""
    reps = []
    for r in range(n_rep):
        yt_all, pt_all, th_all, sx_all = [], [], [], []
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=200 + r).split(X, y):
            Xtr, ytr = X.iloc[tr], y[tr]
            inner = cross_val_predict(clone(model), Xtr, ytr, cv=StratifiedKFold(5, shuffle=True, random_state=r), method="predict_proba")[:, 1]
            m = clone(model).fit(Xtr, ytr)
            pte = m.predict_proba(X.iloc[te])[:, 1]
            sx_tr, sx_te = sex[tr], sex[te]
            th = np.full(len(te), 0.5)
            if strategy == "youden":
                th[:] = youden(ytr, inner)
            elif strategy == "sens90":
                th[:] = pick_threshold(ytr, inner, 0.90)
            elif strategy == "sens90_by_sex":
                for s in (0, 1):
                    th[sx_te == s] = pick_threshold(ytr[sx_tr == s], inner[sx_tr == s], 0.90)
            yt_all.append(y[te]); pt_all.append(pte); th_all.append(th); sx_all.append(sx_te)
        reps.append(tuple(np.concatenate(a) for a in (yt_all, pt_all, th_all, sx_all)))
    return reps

def summarize(reps, mask_fn=lambda s: np.ones_like(s, bool)):
    ss = []
    for yt, pt, th, sx in reps:
        m = mask_fn(sx)
        yy, pr = yt[m], (pt[m] >= th[m]).astype(int)
        ss.append((((pr == 1) & (yy == 1)).sum() / (yy == 1).sum(), ((pr == 0) & (yy == 0)).sum() / (yy == 0).sum(), th[m].mean()))
    a = np.array(ss)
    return a.mean(0), a.std(0)

strategies = {"sabit_0.50": "fixed", "youden (nested)": "youden", "sens>=0.90 (nested)": "sens90"}
all_reps, rows = {}, []
for label, key in strategies.items():
    reps = nested_predictions(key)
    all_reps[key] = reps
    mu, sd = summarize(reps)
    # bootstrap CI: ilk tekrarin birlesik tahminleri uzerinden
    yt, pt, th, _ = reps[0]
    pred = (pt >= th).astype(float)
    lo_s, hi_s = boot_mean_ci(pred[yt == 1])
    lo_p, hi_p = boot_mean_ci(1 - pred[yt == 0])
    rows.append({"strateji": label, "ort_esik": mu[2], "duyarlilik": mu[0], "duyarlilik_sd": sd[0], "dur_ci": f"[{lo_s:.2f},{hi_s:.2f}]",
                 "ozgulluk": mu[1], "ozgulluk_sd": sd[1], "ozg_ci": f"[{lo_p:.2f},{hi_p:.2f}]"})
tab = pd.DataFrame(rows)
save_csv(tab.round(3), "threshold_nested.csv")
print("\nNested esik sonuclari (5 tekrar x 5 kat):\n", tab.round(3).to_string(index=False))

# ---- 3) Cinsiyete gore: ortak vs cinsiyete ozel esik ----
reps_sex = nested_predictions("sens90_by_sex")
rows = []
for label, reps in [("sabit_0.50", all_reps["fixed"]), ("ortak esik sens>=0.90", all_reps["sens90"]), ("cinsiyete ozel sens>=0.90", reps_sex)]:
    for s, lab in [(1, "erkek"), (0, "kadin")]:
        mu, sd = summarize(reps, lambda sx, s=s: sx == s)
        rows.append({"strateji": label, "cinsiyet": lab, "ort_esik": mu[2], "duyarlilik": mu[0], "duyarlilik_sd": sd[0],
                     "ozgulluk": mu[1], "ozgulluk_sd": sd[1]})
tb = pd.DataFrame(rows)
save_csv(tb.round(3), "threshold_by_sex.csv")
print("\nCinsiyete gore:\n", tb.round(3).to_string(index=False))
gap = lambda lab: (tb[(tb.strateji == lab) & (tb.cinsiyet == "erkek")].duyarlilik.values[0]
                   - tb[(tb.strateji == lab) & (tb.cinsiyet == "kadin")].duyarlilik.values[0])
sprint["sens_gap_male_minus_female"] = {s: gap(s) for s in tb.strateji.unique()}
print("Duyarlilik farki (erkek - kadin):", sprint["sens_gap_male_minus_female"])

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for lab, c in [("erkek", "#2980b9"), ("kadin", "#c0392b")]:
    m = sex == (1 if lab == "erkek" else 0)
    ax[0].plot(THRESHOLDS, [sens_spec(y[m], p[m], t)[0] for t in THRESHOLDS], color=c, label=f"duyarlilik {lab}")
    ax[0].plot(THRESHOLDS, [sens_spec(y[m], p[m], t)[1] for t in THRESHOLDS], color=c, ls="--", label=f"ozgulluk {lab}")
ax[0].set_xlabel("esik"); ax[0].set_title("Cinsiyete gore duyarlilik/ozgulluk (OOF)"); ax[0].legend(fontsize=8)
pr, rc, _ = precision_recall_curve(y, p)
ax[1].plot(rc, pr, color="#2c3e50"); ax[1].axhline(y.mean(), color="gray", ls=":", label="prevalans")
ax[1].set_xlabel("recall"); ax[1].set_ylabel("precision"); ax[1].set_title(f"PR egrisi (AP={mt['avg_precision']['value']:.3f})"); ax[1].legend()
plt.tight_layout(); plt.savefig("figures/7_threshold_sex.png", dpi=120); plt.close()

# ---- 4) Ozellik sadelestirme + ozellik muhendisligi (tekrarli CV, duzeltilmis t-testi) ----
Xe = X.copy()
Xe["thalach_ratio"] = Xe["thalach"] / (220 - Xe["age"])      # yas beklentisine gore maks. kalp hizi orani
simple_num, simple_cat = ["age", "thalach", "oldpeak"], ["sex", "cp", "restecg", "exang", "slope", "ca", "thal"]
cands = {
    "tum ozellikler (baz)": make_logreg(),
    "sade (chol,fbs,trestbps cikarildi)": make_logreg(simple_num, simple_cat),
    "baz + thalach_ratio": make_logreg(NUM + ["thalach_ratio"], CAT),
    "sade + thalach_ratio": make_logreg(simple_num + ["thalach_ratio"], simple_cat),
}
sc = paired_fold_scores(cands, Xe, y_s)
base = sc["tum ozellikler (baz)"]
rows = []
for k, v in sc.items():
    d = v - base
    t, pv = corrected_ttest(d, 242, 61) if k != "tum ozellikler (baz)" else (np.nan, np.nan)
    rows.append({"ozellik_seti": k, "auc_ort": v.mean(), "auc_sd": v.std(ddof=1), "fark_baza": d.mean(), "t": t, "p": pv})
fs = pd.DataFrame(rows)
save_csv(fs.round(4), "feature_sets.csv")
print("\nOzellik setleri (5x5 CV):\n", fs.round(4).to_string(index=False))
sprint["feature_sets_any_significant"] = bool((fs["p"].dropna() < 0.05).any())
save_json(sprint, "sprint1.json")
