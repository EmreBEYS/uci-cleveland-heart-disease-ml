import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, brier_score_loss, roc_curve

COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
        "exang", "oldpeak", "slope", "ca", "thal", "num"]
NUM = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CAT = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
rng = np.random.default_rng(42)

def load(name):
    d = pd.read_csv(f"data/raw/processed.{name}.data", header=None, names=COLS, na_values="?").astype(float)
    d.loc[d["chol"] == 0, "chol"] = np.nan          # Switzerland/VA'da 0 = eksik
    d.loc[d["trestbps"] == 0, "trestbps"] = np.nan
    d["target"] = (d["num"] > 0).astype(int)
    return d

def pre(num, cat):
    return ColumnTransformer([
        ("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num),
        ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                          ("o", OneHotEncoder(handle_unknown="ignore"))]), cat)])

def lr(num=NUM, cat=CAT):
    return Pipeline([("pre", pre(num, cat)), ("clf", LogisticRegression(C=0.1, max_iter=2000))])

def rf(num=NUM, cat=CAT):
    return Pipeline([("pre", pre(num, cat)),
                     ("clf", RandomForestClassifier(300, max_depth=5, min_samples_leaf=5, random_state=42))])

def ece(y, p, bins=10):
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any())

def boot_ci(y, p, fn, n=2000):
    v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) > 1:
            v.append(fn(y[i], p[i]))
    return np.percentile(v, [2.5, 97.5])

cle = load("cleveland")
X, y = cle[NUM + CAT], cle["target"].values
cv = StratifiedKFold(5, shuffle=True, random_state=42)

# ---------- 1) Dummy baseline + bootstrap CI ----------
print("=== 1) Baseline ve %95 bootstrap guven araligi (OOF tahminler) ===")
oof = {}
for name, m in [("Dummy(prior)", DummyClassifier(strategy="prior")), ("LogReg", lr()), ("RandomForest", rf())]:
    mm = m if name.startswith("Dummy") else m
    p = cross_val_predict(mm if name.startswith("Dummy") else mm, X, y, cv=cv, method="predict_proba")[:, 1]
    oof[name] = p
    lo, hi = boot_ci(y, p, roc_auc_score)
    print(f"{name:13s} AUC {roc_auc_score(y, p):.3f}  [{lo:.3f}, {hi:.3f}]   Brier {brier_score_loss(y, p):.3f}  ECE {ece(y, p):.3f}")

# ---------- 2) Istatistiksel karsilastirma: Nadeau-Bengio duzeltmeli t-testi ----------
print("\n=== 2) LogReg vs RandomForest: duzeltilmis tekrarli CV t-testi (5x5) ===")
rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=7)
diffs = []
for tr, te in rcv.split(X, y):
    a = roc_auc_score(y[te], lr().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1])
    b = roc_auc_score(y[te], rf().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1])
    diffs.append(a - b)
d = np.array(diffs); k = len(d)
t = d.mean() / np.sqrt((1 / k + 0.25) * d.var(ddof=1))
pval = 2 * stats.t.sf(abs(t), k - 1)
print(f"Ortalama AUC farki (LR-RF) = {d.mean():+.4f}, t = {t:.2f}, p = {pval:.3f}  -> "
      f"{'anlamli fark VAR' if pval < 0.05 else 'anlamli fark YOK'}")

# ---------- 3) Kalibrasyon ----------
print("\n=== 3) Kalibrasyon (LogReg) ===")
lr_cal = Pipeline([("pre", pre(NUM, CAT)),
                   ("clf", CalibratedClassifierCV(LogisticRegression(C=0.1, max_iter=2000), method="sigmoid", cv=3))])
p_raw = oof["LogReg"]
p_cal = cross_val_predict(lr_cal, X, y, cv=cv, method="predict_proba")[:, 1]
for n_, p in [("ham", p_raw), ("sigmoid-kalibre", p_cal)]:
    print(f"{n_:16s} Brier {brier_score_loss(y, p):.3f}  ECE {ece(y, p):.3f}  AUC {roc_auc_score(y, p):.3f}")

# ---------- 4) Esik secimi (klinik: kacirilan hasta pahali) ----------
print("\n=== 4) Esik analizi (LogReg OOF) ===")
ths = np.linspace(0.05, 0.95, 91)
sens = np.array([((p_raw >= t_) & (y == 1)).sum() / (y == 1).sum() for t_ in ths])
spec = np.array([((p_raw < t_) & (y == 0)).sum() / (y == 0).sum() for t_ in ths])
for target in (0.85, 0.90, 0.95):
    i = np.where(sens >= target)[0].max()
    print(f"Duyarlilik >= {target:.2f}: esik {ths[i]:.2f} -> sens {sens[i]:.3f}, spec {spec[i]:.3f}")
i50 = np.argmin(abs(ths - 0.5))
print(f"Varsayilan 0.50:             sens {sens[i50]:.3f}, spec {spec[i50]:.3f}")
nb = lambda t_: (((p_raw >= t_) & (y == 1)).sum() - ((p_raw >= t_) & (y == 0)).sum() * t_ / (1 - t_)) / len(y)
net = np.array([nb(t_) for t_ in ths]); treat_all = np.array([y.mean() - (1 - y.mean()) * t_ / (1 - t_) for t_ in ths])

# ---------- 5) Cinsiyet alt grup ----------
print("\n=== 5) Cinsiyete gore performans (LogReg OOF) ===")
sex = cle["sex"].values
for s, lab in [(1, "Erkek"), (0, "Kadin")]:
    m = sex == s
    lo, hi = boot_ci(y[m], p_raw[m], roc_auc_score)
    print(f"{lab:6s} n={m.sum():3d}  hasta orani {y[m].mean():.2f}  AUC {roc_auc_score(y[m], p_raw[m]):.3f} [{lo:.3f}, {hi:.3f}]  "
          f"sens@0.5 {((p_raw[m] >= .5) & (y[m] == 1)).sum() / (y[m] == 1).sum():.2f}")

# ---------- 6) Dis dogrulama: Cleveland'da egit, diger merkezlerde test et ----------
print("\n=== 6) Dis dogrulama (Cleveland'da egitildi) ===")
SAFE_NUM = ["age", "trestbps", "chol", "thalach", "oldpeak"]
SAFE_CAT = ["sex", "cp", "fbs", "restecg", "exang"]          # ca/thal/slope diger merkezlerde cogunlukla eksik
ext = {}
for site in ["hungarian", "va", "switzerland"]:
    d_ = load(site)
    miss = d_[["slope", "ca", "thal"]].isna().mean().round(2).to_dict()
    full = lr().fit(X, y).predict_proba(d_[NUM + CAT])[:, 1]
    red = lr(SAFE_NUM, SAFE_CAT).fit(cle[SAFE_NUM + SAFE_CAT], y).predict_proba(d_[SAFE_NUM + SAFE_CAT])[:, 1]
    ext[site] = (d_["target"].values, full, red)
    yy = d_["target"].values
    print(f"{site:12s} n={len(d_):3d} hasta%={yy.mean():.2f} eksik(slope,ca,thal)={list(miss.values())}  "
          f"AUC tam {roc_auc_score(yy, full):.3f} | AUC sade(ca/thal/slope yok) {roc_auc_score(yy, red):.3f}")

# ---------- Grafikler ----------
fig, ax = plt.subplots(2, 2, figsize=(13, 10))
for p, n_, c in [(p_raw, "ham", "#2c3e50"), (p_cal, "sigmoid", "#e67e22")]:
    fr, mp = calibration_curve(y, p, n_bins=8, strategy="quantile")
    ax[0, 0].plot(mp, fr, "o-", label=n_, color=c)
ax[0, 0].plot([0, 1], [0, 1], "k--", lw=1); ax[0, 0].set_title("Kalibrasyon egrisi (LogReg, OOF)")
ax[0, 0].set_xlabel("tahmin edilen olasilik"); ax[0, 0].set_ylabel("gozlenen hasta orani"); ax[0, 0].legend()
ax[0, 1].plot(ths, sens, label="Duyarlilik", color="#c0392b"); ax[0, 1].plot(ths, spec, label="Ozgulluk", color="#27ae60")
ax[0, 1].axvline(0.5, color="gray", ls=":"); ax[0, 1].set_title("Esige gore duyarlilik / ozgulluk"); ax[0, 1].set_xlabel("esik"); ax[0, 1].legend()
ax[1, 0].plot(ths, net, label="LogReg", color="#2c3e50"); ax[1, 0].plot(ths, treat_all, label="Herkesi tedavi et", color="gray")
ax[1, 0].axhline(0, color="k", lw=1, label="Kimseyi tedavi etme"); ax[1, 0].set_ylim(-0.1, 0.6)
ax[1, 0].set_title("Karar egrisi (net fayda)"); ax[1, 0].set_xlabel("esik olasiligi"); ax[1, 0].legend()
sites = list(ext); w = 0.35; xs = np.arange(len(sites))
ax[1, 1].bar(xs - w / 2, [roc_auc_score(ext[s][0], ext[s][1]) for s in sites], w, label="tum ozellikler (eksikler impute)", color="#8e44ad")
ax[1, 1].bar(xs + w / 2, [roc_auc_score(ext[s][0], ext[s][2]) for s in sites], w, label="sade (ca/thal/slope yok)", color="#16a085")
ax[1, 1].axhline(roc_auc_score(y, p_raw), color="k", ls="--", label="Cleveland CV AUC")
ax[1, 1].set_xticks(xs); ax[1, 1].set_xticklabels(sites); ax[1, 1].set_ylim(0.5, 1); ax[1, 1].legend(fontsize=8)
ax[1, 1].set_title("Dis dogrulama AUC")
plt.tight_layout(); plt.savefig("figures/6_advanced.png", dpi=120)
