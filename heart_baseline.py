"""EDA ve baseline modeller (5-fold stratified CV). Cikti: results/baseline.csv"""
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.data import CAT, FEATURES, NUM, load_site
from src.evaluation import save_csv
from src.preprocessing import make_pre, make_rf

df = load_site("cleveland")
print("Shape:", df.shape)
print("\nEksik degerler:\n", df[FEATURES].isna().sum()[lambda s: s > 0])
print("\nOrijinal hedef (num) dagilimi:\n", df["num"].value_counts().sort_index())
print("\nBinary hedef:\n", df["target"].value_counts())
print("\nNumerik ozet:\n", df[NUM].describe().round(1))

X, y = df[FEATURES], df["target"]
models = {
    "LogReg": LogisticRegression(max_iter=1000),
    "SVC": SVC(),
    "RandomForest": make_rf().named_steps["clf"].set_params(max_depth=None, min_samples_leaf=1),
    "GradBoost": GradientBoostingClassifier(random_state=42),
}
cv = StratifiedKFold(5, shuffle=True, random_state=42)
rows = []
for name, m in models.items():
    pipe = Pipeline([("pre", make_pre(NUM, CAT)), ("clf", m)])
    row = {"model": name}
    for metric in ["accuracy", "roc_auc"]:
        s = cross_val_score(pipe, X, y, cv=cv, scoring=metric)
        row[f"{metric}_mean"], row[f"{metric}_std"] = round(s.mean(), 3), round(s.std(), 3)
    rows.append(row)
    print(row)
save_csv(pd.DataFrame(rows), "baseline.csv")
