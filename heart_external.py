"""Sprint 3: adil dis dogrulama, leave-one-site-out, merkez farki analizi.
Ciktilar: results/external_validation.csv, results/loso.csv, results/site_summary.csv, results/missingness.csv, figures/12_external.png"""
import warnings
warnings.filterwarnings("ignore", message="Skipping features without any observed values")  # Switzerland: chol tamamen eksik
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

from src.data import CAT, COMMON, COMMON_CAT, COMMON_NUM, FEATURES, NUM, SITES, load_all
from src.evaluation import boot_ci, ece, oof_proba, save_csv
from src.preprocessing import make_logreg

allx = load_all()
cle = allx[allx.site == "cleveland"]

# ---- 1) Merkez ozeti: hasta orani + eksik veri ----
miss = allx.groupby("site")[FEATURES].apply(lambda d: d.isna().mean()).reindex(SITES).round(2)
miss.index.name = "site"
save_csv(miss.reset_index(), "missingness.csv")
print("Eksik veri orani (merkezlere gore):\n", miss.T.to_string())
summ = allx.groupby("site").agg(n=("target", "size"), prevalence=("target", "mean"), age=("age", "mean"),
                                 male=("sex", "mean"), thalach=("thalach", "mean"), oldpeak=("oldpeak", "mean")).reindex(SITES)
print("\nMerkez ozeti:\n", summ.round(2).to_string())


def calib_stats(y, p):
    """Calibration-in-the-large (ort. tahmin - gozlenen) + kalibrasyon egimi."""
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    slope = LogisticRegression(C=1e6, max_iter=1000).fit(z, y).coef_[0, 0] if len(set(y)) > 1 else np.nan
    return float(p.mean() - y.mean()), float(slope)


# ---- 2) Cleveland'da egit, diger merkezlerde test (adil: sadece ortak ozellikler vs tum ozellikler) ----
rows = []
for site in SITES[1:]:
    d = allx[allx.site == site]
    yy = d["target"].values
    for label, num, cat in [("tum ozellikler (eksikler impute edilir)", NUM, CAT), ("ortak 10 ozellik", COMMON_NUM, COMMON_CAT)]:
        m = make_logreg(num, cat).fit(cle[num + cat], cle["target"])
        p = m.predict_proba(d[num + cat])[:, 1]
        lo, hi = boot_ci(yy, p, roc_auc_score)
        citl, slope = calib_stats(yy, p)
        rows.append({"test_site": site, "ozellikler": label, "n": len(d), "prevalence": yy.mean(), "auc": roc_auc_score(yy, p),
                     "ci_lo": lo, "ci_hi": hi, "brier": brier_score_loss(yy, p), "ece": ece(yy, p),
                     "ort_tahmin_eksi_gozlenen": citl, "kalibrasyon_egimi": slope})
    # merkez-ici CV: bu merkezin kendi verisinde ne kadar ayirt edilebilir? (ortak ozellikler)
    cvp = oof_proba(make_logreg(COMMON_NUM, COMMON_CAT), d[COMMON], d["target"], n_splits=5 if min(np.bincount(yy)) >= 5 else 3)
    lo, hi = boot_ci(yy, cvp, roc_auc_score)
    rows.append({"test_site": site, "ozellikler": "merkez-ici 5-kat CV (ortak 10)", "n": len(d), "prevalence": yy.mean(),
                 "auc": roc_auc_score(yy, cvp), "ci_lo": lo, "ci_hi": hi, "brier": brier_score_loss(yy, cvp), "ece": ece(yy, cvp)})
ext = pd.DataFrame(rows)
save_csv(ext.round(4), "external_validation.csv")
print("\nDis dogrulama:\n", ext.round(3).to_string(index=False))

# ---- 3) Leave-one-site-out (ortak ozellikler, kalan 3 merkez birlikte egitim) ----
rows = []
for site in SITES:
    tr, te = allx[allx.site != site], allx[allx.site == site]
    m = make_logreg(COMMON_NUM, COMMON_CAT).fit(tr[COMMON], tr["target"])
    p = m.predict_proba(te[COMMON])[:, 1]
    yy = te["target"].values
    lo, hi = boot_ci(yy, p, roc_auc_score)
    citl, slope = calib_stats(yy, p)
    # merkeze ozel kesisim duzeltmesi: AUC ayni kalir, ama Brier ne kadar duzelir?
    z = np.log(p / (1 - p)); shift = LogisticRegression(C=1e6, max_iter=1000).fit(z.reshape(-1, 1), yy)
    p_rc = shift.predict_proba(z.reshape(-1, 1))[:, 1]
    rows.append({"test_site": site, "n_train": len(tr), "n_test": len(te), "prevalence": yy.mean(), "auc": roc_auc_score(yy, p),
                 "ci_lo": lo, "ci_hi": hi, "brier": brier_score_loss(yy, p), "brier_recalibrated": brier_score_loss(yy, p_rc),
                 "ort_tahmin_eksi_gozlenen": citl, "kalibrasyon_egimi": slope})
loso = pd.DataFrame(rows)
save_csv(loso.round(4), "loso.csv")
print("\nLeave-one-site-out:\n", loso.round(3).to_string(index=False))

fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
e = ext[ext.ozellikler != "tum ozellikler (eksikler impute edilir)"]
piv = e.pivot(index="test_site", columns="ozellikler", values="auc").reindex(SITES[1:])
piv.plot.bar(ax=ax[0], rot=0, color=["#16a085", "#2c3e50"]); ax[0].axhline(0.918, color="k", ls="--", lw=1)
ax[0].set_ylim(0.5, 1); ax[0].set_title("AUC: Cleveland-egitimli vs merkez-ici CV"); ax[0].legend(fontsize=7)
ax[1].bar(summ.index, summ.prevalence, color="#c0392b"); ax[1].set_title("Hasta orani (merkez)"); ax[1].set_ylim(0, 1)
ax[2].bar(loso.test_site, loso.auc, yerr=[loso.auc - loso.ci_lo, loso.ci_hi - loso.auc], color="#8e44ad", capsize=4)
ax[2].set_ylim(0.5, 1); ax[2].set_title("Leave-one-site-out AUC (95% CI)")
plt.tight_layout(); plt.savefig("figures/12_external.png", dpi=120)
save_csv(summ.round(3).reset_index(), "site_summary.csv")
