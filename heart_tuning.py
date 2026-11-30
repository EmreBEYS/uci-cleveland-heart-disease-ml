"""Nested CV ile hiperparametre tuning. Cikti: results/tuning.csv"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.data import load_cleveland
from src.evaluation import save_csv
from src.preprocessing import make_pre

X_full, y = load_cleveland()

grids = {
    "LogReg": (LogisticRegression(max_iter=5000, solver="liblinear"),
               {"clf__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10], "clf__l1_ratio": [0, 1]}),
    "SVC": (SVC(), {"clf__C": [0.1, 0.3, 1, 3, 10], "clf__gamma": ["scale", 0.01, 0.03, 0.1],
                    "clf__kernel": ["rbf", "linear"]}),
    "RandomForest": (RandomForestClassifier(n_estimators=300, random_state=42),
                     {"clf__max_depth": [2, 3, 5, None], "clf__min_samples_leaf": [1, 3, 5],
                      "clf__max_features": ["sqrt", 0.5]}),
}
feature_sets = {
    "tum_ozellikler": (["age", "trestbps", "chol", "thalach", "oldpeak"],
                       ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]),
    "sade (chol,fbs,trestbps yok)": (["age", "thalach", "oldpeak"],
                                     ["sex", "cp", "restecg", "exang", "slope", "ca", "thal"]),
}

rows = []
for fs_name, (nc, cc) in feature_sets.items():
    X = X_full[nc + cc]
    for name, (clf, grid) in grids.items():
        pipe = Pipeline([("pre", make_pre(nc, cc)), ("clf", clf)])
        gs = GridSearchCV(pipe, grid, cv=StratifiedKFold(3, shuffle=True, random_state=1),
                          scoring="roc_auc", n_jobs=-1)
        accs, aucs = [], []
        for rep in range(3):
            outer = StratifiedKFold(5, shuffle=True, random_state=100 + rep)
            r = cross_validate(gs, X, y, cv=outer, scoring=["accuracy", "roc_auc"])
            accs += list(r["test_accuracy"]); aucs += list(r["test_roc_auc"])
        gs.fit(X, y)
        rows.append({"feature_set": fs_name, "model": name, "acc_mean": np.mean(accs), "acc_std": np.std(accs),
                     "auc_mean": np.mean(aucs), "auc_std": np.std(aucs), "best_params": str(gs.best_params_)})
        print(f"{fs_name:30s} {name:13s} acc {np.mean(accs):.3f}  auc {np.mean(aucs):.3f}  {gs.best_params_}", flush=True)
save_csv(pd.DataFrame(rows).round(4), "tuning.csv")
