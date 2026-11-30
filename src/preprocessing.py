"""Ortak on isleme ve model fabrikalari. Tum on isleme pipeline icinde (sizinti yok)."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CAT, NUM


def make_pre(num=NUM, cat=CAT, drop=None) -> ColumnTransformer:
    return ColumnTransformer([
        ("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), list(num)),
        ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                          ("o", OneHotEncoder(handle_unknown="ignore", drop=drop))]), list(cat)),
    ])


def make_logreg(num=NUM, cat=CAT, C=0.1, l1_ratio=0, **kw) -> Pipeline:
    """l1_ratio=0 -> L2, 1 -> L1 (sklearn 1.8+ 'penalty' parametresi yerine)."""
    solver = "liblinear" if l1_ratio == 1 else "lbfgs"
    return Pipeline([("pre", make_pre(num, cat)),
                     ("clf", LogisticRegression(C=C, l1_ratio=l1_ratio, solver=solver, max_iter=5000, **kw))])


def make_rf(num=NUM, cat=CAT, **kw) -> Pipeline:
    params = dict(n_estimators=300, max_depth=5, min_samples_leaf=5, random_state=42)
    params.update(kw)
    return Pipeline([("pre", make_pre(num, cat)), ("clf", RandomForestClassifier(**params))])


def make_xgb(num=NUM, cat=CAT, **kw) -> Pipeline:
    from xgboost import XGBClassifier
    params = dict(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8,
                  colsample_bytree=0.8, min_child_weight=3, reg_lambda=5.0,
                  eval_metric="logloss", random_state=42, n_jobs=1)
    params.update(kw)
    return Pipeline([("pre", make_pre(num, cat)), ("clf", XGBClassifier(**params))])


def feature_names(pipe: Pipeline) -> list[str]:
    return list(pipe.named_steps["pre"].get_feature_names_out())


def sigmoid(z):
    return 1 / (1 + np.exp(-z))
