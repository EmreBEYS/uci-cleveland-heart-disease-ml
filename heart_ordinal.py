"""Sprint 3: ordinal / coklu sinif (num 0-4): multinomial LogReg, Frank-Hall ordinal LogReg, OrderedLogit.
Ciktilar: results/ordinal.csv, results/ordinal_confusion_*.csv, results/ordinal_vs_binary.csv, figures/13_ordinal.png"""
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, mean_absolute_error, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline

from src.data import load_site, FEATURES
from src.evaluation import corrected_ttest, save_csv
from src.ordinal import FrankHallLogReg, OrderedLogit
from src.preprocessing import make_logreg, make_pre

d = load_site("cleveland")
X, yo = d[FEATURES], d["num"].astype(int).values
yb = (yo > 0).astype(int)
print("Sinif dagilimi (0-4):", np.bincount(yo))

models = {
    "Multinomial LogReg": Pipeline([("pre", make_pre()), ("clf", LogisticRegression(C=0.1, max_iter=5000))]),
    "Frank-Hall ordinal LogReg": Pipeline([("pre", make_pre()), ("clf", FrankHallLogReg(C=0.1))]),
    "OrderedLogit (statsmodels)": Pipeline([("pre", make_pre(drop="first")), ("clf", OrderedLogit())]),
}
binary_ref = make_logreg()


def binary_score(pipe, Xte):
    clf = pipe.named_steps["clf"]
    Xt = pipe.named_steps["pre"].transform(Xte)
    if hasattr(clf, "binary_score"):
        return clf.binary_score(Xt)
    return 1 - clf.predict_proba(Xt)[:, 0]


rows, store = [], {}
for name, m in models.items():
    preds, auc_b, auc_ref, fold_y = np.zeros((5, len(yo)), int), [], [], []
    qwk, mae, acc = [], [], []
    for rep in range(5):
        pr = np.zeros(len(yo), int)
        sb = np.zeros(len(yo))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=500 + rep).split(X, yo):
            mm = clone(m).fit(X.iloc[tr], yo[tr])
            pr[te] = mm.predict(X.iloc[te])
            sb[te] = binary_score(mm, X.iloc[te])
        preds[rep] = pr
        qwk.append(cohen_kappa_score(yo, pr, weights="quadratic")); mae.append(mean_absolute_error(yo, pr)); acc.append(accuracy_score(yo, pr))
        auc_b.append(roc_auc_score(yb, sb))
    store[name] = preds[0]
    cm = pd.DataFrame(confusion_matrix(yo, preds[0], labels=range(5)), index=[f"gercek_{i}" for i in range(5)], columns=[f"tahmin_{i}" for i in range(5)])
    save_csv(cm.reset_index(), "ordinal_confusion_" + name.split()[0].lower().replace("-", "") + ".csv")
    rows.append({"model": name, "accuracy": np.mean(acc), "qwk": np.mean(qwk), "qwk_sd": np.std(qwk), "mae": np.mean(mae), "binary_auc_from_ordinal": np.mean(auc_b)})
    print(f"\n{name}\n", cm.to_string())
    print(rows[-1])
res = pd.DataFrame(rows)
save_csv(res.round(4), "ordinal.csv")

# ---- Ordinal bilgi binary performansi artiriyor mu? (ayni katlarda 5x5, duzeltilmis t-testi) ----
rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=7)
sc = {"binary LogReg (referans)": [], "Multinomial -> P(y>0)": [], "Frank-Hall -> P(y>0)": [], "OrderedLogit -> P(y>0)": []}
strat = yo  # katlari 0-4 sinifina gore tabakala
for tr, te in rcv.split(X, strat):
    b = clone(binary_ref).fit(X.iloc[tr], yb[tr])
    sc["binary LogReg (referans)"].append(roc_auc_score(yb[te], b.predict_proba(X.iloc[te])[:, 1]))
    for k, nm in [("Multinomial -> P(y>0)", "Multinomial LogReg"), ("Frank-Hall -> P(y>0)", "Frank-Hall ordinal LogReg"), ("OrderedLogit -> P(y>0)", "OrderedLogit (statsmodels)")]:
        mm = clone(models[nm]).fit(X.iloc[tr], yo[tr])
        sc[k].append(roc_auc_score(yb[te], binary_score(mm, X.iloc[te])))
sc = {k: np.array(v) for k, v in sc.items()}
rows = []
for k, v in sc.items():
    dlt = v - sc["binary LogReg (referans)"]
    t, p = (np.nan, np.nan) if k.startswith("binary") else corrected_ttest(dlt, 242, 61)
    rows.append({"yontem": k, "auc": v.mean(), "auc_sd": v.std(ddof=1), "fark": dlt.mean(), "t": t, "p": p})
ob = pd.DataFrame(rows)
save_csv(ob.round(4), "ordinal_vs_binary.csv")
print("\nOrdinal bilgi binary AUC'yi artiriyor mu?\n", ob.round(4).to_string(index=False))

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, (nm, pr) in zip(axes, store.items()):
    cm = confusion_matrix(yo, pr, labels=range(5))
    ax.imshow(cm, cmap="Blues")
    for i in range(5):
        for j in range(5):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_title(f"{nm}\nQWK={res.set_index('model').loc[nm, 'qwk']:.2f}", fontsize=9); ax.set_xlabel("tahmin"); ax.set_ylabel("gercek")
plt.tight_layout(); plt.savefig("figures/13_ordinal.png", dpi=120)
