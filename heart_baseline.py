import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC

cols = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
        "exang", "oldpeak", "slope", "ca", "thal", "num"]
df = pd.read_csv("data/raw/processed.cleveland.data", header=None, names=cols, na_values="?")

print("Shape:", df.shape)
print("\nMissing values:\n", df.isna().sum()[df.isna().sum() > 0])
print("\nOriginal target (num) dagilimi:\n", df["num"].value_counts().sort_index())

# Binary hedef: 0 = hastalik yok, 1 = var (num > 0)
df["target"] = (df["num"] > 0).astype(int)
print("\nBinary target dagilimi:\n", df["target"].value_counts())
print("\nNumerik ozet:\n", df[["age", "trestbps", "chol", "thalach", "oldpeak"]].describe().round(1))

X, y = df.drop(columns=["num", "target"]), df["target"]
num_cols = ["age", "trestbps", "chol", "thalach", "oldpeak"]
cat_cols = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]

pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
])

models = {
    "LogReg": LogisticRegression(max_iter=1000),
    "SVC": SVC(),
    "RandomForest": RandomForestClassifier(n_estimators=300, random_state=42),
    "GradBoost": GradientBoostingClassifier(random_state=42),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
print("\n5-fold CV sonuclari:")
for name, m in models.items():
    pipe = Pipeline([("pre", pre), ("clf", m)])
    for metric in ["accuracy", "roc_auc"]:
        s = cross_val_score(pipe, X, y, cv=cv, scoring=metric)
        print(f"{name:13s} {metric:9s} {s.mean():.3f} +/- {s.std():.3f}")
