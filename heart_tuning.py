import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

cols = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
        "exang", "oldpeak", "slope", "ca", "thal", "num"]
df = pd.read_csv("data/raw/processed.cleveland.data", header=None, names=cols, na_values="?")
y = (df["num"] > 0).astype(int)
X_full = df.drop(columns="num")

def make_pre(num_cols, cat_cols):
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])

grids = {
    "LogReg": (LogisticRegression(max_iter=5000),
               {"clf__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10], "clf__penalty": ["l1", "l2"], "clf__solver": ["liblinear"]}),
    "SVC": (SVC(),
            {"clf__C": [0.1, 0.3, 1, 3, 10], "clf__gamma": ["scale", 0.01, 0.03, 0.1], "clf__kernel": ["rbf", "linear"]}),
    "RandomForest": (RandomForestClassifier(n_estimators=300, random_state=42),
                     {"clf__max_depth": [2, 3, 5, None], "clf__min_samples_leaf": [1, 3, 5], "clf__max_features": ["sqrt", 0.5]}),
}

feature_sets = {
    "tum_ozellikler": (["age", "trestbps", "chol", "thalach", "oldpeak"], ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]),
    "sade (chol,fbs,trestbps yok)": (["age", "thalach", "oldpeak"], ["sex", "cp", "restecg", "exang", "slope", "ca", "thal"]),
}

# Nested CV: ic dongu tuning (3-fold), dis dongu tarafsiz skor (5-fold x 3 tekrar)
rows = []
for fs_name, (nc, cc) in feature_sets.items():
    X = X_full[nc + cc]
    for name, (clf, grid) in grids.items():
        pipe = Pipeline([("pre", make_pre(nc, cc)), ("clf", clf)])
        inner = StratifiedKFold(3, shuffle=True, random_state=1)
        gs = GridSearchCV(pipe, grid, cv=inner, scoring="roc_auc", n_jobs=-1)
        accs, aucs = [], []
        for rep in range(3):
            outer = StratifiedKFold(5, shuffle=True, random_state=100 + rep)
            r = cross_validate(gs, X, y, cv=outer, scoring=["accuracy", "roc_auc"], n_jobs=1)
            accs += list(r["test_accuracy"]); aucs += list(r["test_roc_auc"])
        gs.fit(X, y)
        rows.append((fs_name, name, np.mean(accs), np.std(accs), np.mean(aucs), np.std(aucs), gs.best_params_))
        print(f"{fs_name:30s} {name:13s} acc {np.mean(accs):.3f}+/-{np.std(accs):.3f}  auc {np.mean(aucs):.3f}+/-{np.std(aucs):.3f}", flush=True)
        print("    tum veride en iyi params:", gs.best_params_, flush=True)
