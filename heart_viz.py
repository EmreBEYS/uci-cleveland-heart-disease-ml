import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from src.data import CAT, FEATURES, NUM, load_site
from src.preprocessing import make_logreg, make_rf

os.makedirs("figures", exist_ok=True)
df = load_site("cleveland")
X, y = df[FEATURES], df["target"]
num_cols, cat_cols = NUM, CAT

# 1) Sayisal dagilimlar
fig, axes = plt.subplots(1, 5, figsize=(18, 3.5))
for ax, c in zip(axes, num_cols):
    sns.kdeplot(data=df, x=c, hue="target", fill=True, common_norm=False, ax=ax, warn_singular=False)
plt.tight_layout(); plt.savefig("figures/1_numeric_distributions.png", dpi=120); plt.close()

# 2) Kategorik: hastalik orani
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for ax, c in zip(axes.ravel(), cat_cols):
    rate = df.groupby(c)["target"].mean()
    ax.bar(rate.index.astype(str), rate.values, color="#c0392b")
    ax.set_title(f"{c}: hastalik orani"); ax.set_ylim(0, 1)
plt.tight_layout(); plt.savefig("figures/2_categorical_rates.png", dpi=120); plt.close()

# 3) Korelasyon
plt.figure(figsize=(9, 7))
sns.heatmap(df[FEATURES + ["target"]].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.tight_layout(); plt.savefig("figures/3_correlation.png", dpi=120); plt.close()

lr = make_logreg(C=1.0)
rf = make_rf(max_depth=None, min_samples_leaf=1)

# 4) CV confusion matrix + ROC (LogReg)
cv = StratifiedKFold(5, shuffle=True, random_state=42)
proba = cross_val_predict(lr, X, y, cv=cv, method="predict_proba")[:, 1]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
ConfusionMatrixDisplay.from_predictions(y, proba > 0.5, ax=axes[0], display_labels=["Saglikli", "Hasta"], colorbar=False)
RocCurveDisplay.from_predictions(y, proba, ax=axes[1], name="LogReg (CV)")
plt.tight_layout(); plt.savefig("figures/4_cm_roc.png", dpi=120); plt.close()

# 5) Feature onemi: LogReg katsayilari + RF + permutation (orijinal ozellik duzeyinde)
lr.fit(X, y)
names = lr.named_steps["pre"].get_feature_names_out()
coef = pd.Series(lr.named_steps["clf"].coef_[0], index=names).sort_values()
rf.fit(X, y)
rf_imp = pd.Series(rf.named_steps["clf"].feature_importances_, index=names).sort_values()

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
rf.fit(X_tr, y_tr)
perm = permutation_importance(rf, X_te, y_te, n_repeats=30, random_state=42, scoring="roc_auc")
perm_s = pd.Series(perm.importances_mean, index=X.columns).sort_values()

fig, axes = plt.subplots(1, 3, figsize=(20, 7))
coef_sel = pd.concat([coef.head(7), coef.tail(7)])
coef_sel.plot.barh(ax=axes[0], color=["#27ae60" if v < 0 else "#c0392b" for v in coef_sel])
axes[0].set_title("LogReg: en guclu 14 katsayi (kirmizi=hastalik yonunde)")
rf_imp.tail(12).plot.barh(ax=axes[1], color="#8e44ad"); axes[1].set_title("RandomForest: impurity importance (top 12)")
perm_s.plot.barh(ax=axes[2], color="#e67e22"); axes[2].set_title("RF permutation importance (test, ozellik duzeyi)")
plt.tight_layout(); plt.savefig("figures/5_feature_importance.png", dpi=120); plt.close()

print("Top LogReg + :\n", coef.tail(6).round(2).to_string())
print("\nTop LogReg - :\n", coef.head(4).round(2).to_string())
print("\nRF impurity top 6:\n", rf_imp.tail(6).round(3)[::-1].to_string())
print("\nRF permutation (ozellik):\n", perm_s.round(3)[::-1].to_string())
