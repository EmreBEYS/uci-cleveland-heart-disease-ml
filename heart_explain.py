"""Sprint 2: SHAP (LogReg=linear, RF/XGB=tree), permutation importance ile karsilastirma, yerel aciklamalar.
Ciktilar: results/importance_comparison.csv, figures/9_shap_global.png, figures/10_shap_beeswarm_logreg.png, figures/11_shap_waterfall.png"""
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold

from src.data import FEATURES, load_cleveland
from src.evaluation import save_csv
from src.preprocessing import feature_names, make_logreg, make_rf, make_xgb

X, y_s = load_cleveland()
y = y_s.values


def origin(name: str) -> str:
    """'cat__cp_4.0' -> 'cp', 'num__age' -> 'age'."""
    n = name.split("__", 1)[1]
    for f in sorted(FEATURES, key=len, reverse=True):
        if n == f or n.startswith(f + "_"):
            return f
    return n


def shap_values(pipe, kind):
    pipe.fit(X, y)
    Xt = pipe.named_steps["pre"].transform(X)
    Xt = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)
    names = feature_names(pipe)
    clf = pipe.named_steps["clf"]
    if kind == "linear":
        sv = shap.LinearExplainer(clf, Xt).shap_values(Xt)
    else:
        sv = shap.TreeExplainer(clf).shap_values(Xt)
        sv = sv[1] if isinstance(sv, list) else (sv[..., 1] if np.ndim(sv) == 3 else sv)
    return np.asarray(sv), Xt, names


def aggregate(sv, names):
    groups = {}
    for j, n in enumerate(names):
        groups.setdefault(origin(n), []).append(j)
    return pd.DataFrame({f: sv[:, idx].sum(1) for f, idx in groups.items()})[FEATURES]


models = {"LogReg": (make_logreg(), "linear"), "RandomForest": (make_rf(), "tree"),
          "XGBoost": (make_xgb(max_depth=1, n_estimators=300, learning_rate=0.03), "tree")}
agg, store = {}, {}
for k, (m, kind) in models.items():
    sv, Xt, names = shap_values(m, kind)
    agg[k] = aggregate(sv, names)
    store[k] = (sv, Xt, names)
shap_imp = pd.DataFrame({k: v.abs().mean() for k, v in agg.items()})

# ---- permutation importance (LogReg, ozellik duzeyi, 5-kat held-out ortalamasi) ----
perm = pd.DataFrame(0.0, index=FEATURES, columns=list(models))
for k, (m, _) in models.items():
    acc = np.zeros(len(FEATURES))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
        mm = m.fit(X.iloc[tr], y[tr])
        r = permutation_importance(mm, X.iloc[te], y[te], n_repeats=20, random_state=0, scoring="roc_auc")
        acc += r.importances_mean / 5
    perm[k] = acc

rows = []
for k in models:
    rho, p = spearmanr(shap_imp[k], perm[k])
    rows.append({"model": k, "spearman_rho": rho, "p": p})
    print(f"{k}: SHAP vs permutation Spearman rho={rho:.2f} (p={p:.3f})")
comp = pd.concat([shap_imp.add_prefix("shap_"), perm.add_prefix("perm_")], axis=1)
for k in models:
    comp[f"rank_shap_{k}"] = comp[f"shap_{k}"].rank(ascending=False).astype(int)
    comp[f"rank_perm_{k}"] = comp[f"perm_{k}"].rank(ascending=False).astype(int)
    comp[f"rank_gap_{k}"] = (comp[f"rank_shap_{k}"] - comp[f"rank_perm_{k}"]).abs()
comp.index.name = "feature"
save_csv(comp.round(4).reset_index(), "importance_comparison.csv")
save_csv(pd.DataFrame(rows).round(4), "importance_rank_agreement.csv")
print(comp.sort_values("shap_LogReg", ascending=False).round(3).to_string())
print("\nBuyuk siralama uyusmazliklari (|rank farki|>=4):")
for k in models:
    big = comp[comp[f"rank_gap_{k}"] >= 4]
    for f, r in big.iterrows():
        print(f"  {k}: {f} SHAP sirasi {r[f'rank_shap_{k}']} vs permutation sirasi {r[f'rank_perm_{k}']}")

# ---- Grafikler ----
fig, axes = plt.subplots(1, 3, figsize=(17, 5.5), sharex=False)
for ax, k in zip(axes, models):
    shap_imp[k].sort_values().plot.barh(ax=ax, color="#8e44ad"); ax.set_title(f"{k}: ort. |SHAP| (ozellik duzeyi)")
plt.tight_layout(); plt.savefig("figures/9_shap_global.png", dpi=120); plt.close()

sv, Xt, names = store["LogReg"]
plt.figure(figsize=(9, 7))
shap.summary_plot(sv, Xt, feature_names=[n.split("__", 1)[1] for n in names], show=False, max_display=15)
plt.tight_layout(); plt.savefig("figures/10_shap_beeswarm_logreg.png", dpi=120); plt.close()

# 4 hasta: OOF'a gore en yuksek riskli TP, en dusuk riskli TN, bir FN, bir FP (LogReg, tum veri fit)
lr = models["LogReg"][0]
p = lr.predict_proba(X)[:, 1]
picks = {"En yuksek risk (hasta)": int(np.argmax(np.where(y == 1, p, -1))),
         "En dusuk risk (saglikli)": int(np.argmin(np.where(y == 0, p, 2))),
         "Kacirilan hasta (FN)": int(np.argmin(np.where(y == 1, p, 2))),
         "Yanlis alarm (FP)": int(np.argmax(np.where(y == 0, p, -1)))}
base = float(np.mean(lr.decision_function(X)))
fig, axes = plt.subplots(2, 2, figsize=(15, 9))
for ax, (title, i) in zip(axes.ravel(), picks.items()):
    contrib = agg["LogReg"].iloc[i].sort_values()
    top = pd.concat([contrib.head(4), contrib.tail(5)]).drop_duplicates()
    ax.barh(top.index, top.values, color=["#27ae60" if v < 0 else "#c0392b" for v in top.values])
    ax.set_title(f"{title}: p={p[i]:.2f}, gercek={y[i]}\n" + ", ".join(f"{f}={X.iloc[i][f]:g}" for f in ["age", "sex", "cp", "thal", "ca"]), fontsize=9)
    ax.set_xlabel("SHAP (log-odds katkisi)")
plt.tight_layout(); plt.savefig("figures/11_shap_waterfall.png", dpi=120); plt.close()
print("\nYerel aciklama hastalari:", picks)
