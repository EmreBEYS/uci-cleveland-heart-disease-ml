"""Veri yukleme. Switzerland/VA'da 0 = eksik oldugu icin chol/trestbps==0 -> NaN."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
        "exang", "oldpeak", "slope", "ca", "thal", "num"]
NUM = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CAT = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
FEATURES = NUM + CAT
SITES = ["cleveland", "hungarian", "va", "switzerland"]
# Dort merkezde de yaygin bulunan ozellikler (ca/thal/slope diger merkezlerde cogunlukla eksik)
COMMON_NUM = ["age", "trestbps", "chol", "thalach", "oldpeak"]
COMMON_CAT = ["sex", "cp", "fbs", "restecg", "exang"]
COMMON = COMMON_NUM + COMMON_CAT


def load_site(name: str) -> pd.DataFrame:
    d = pd.read_csv(RAW / f"processed.{name}.data", header=None, names=COLS, na_values="?").astype(float)
    d.loc[d["chol"] == 0, "chol"] = np.nan
    d.loc[d["trestbps"] == 0, "trestbps"] = np.nan
    d["target"] = (d["num"] > 0).astype(int)
    d["site"] = name
    return d


def load_cleveland() -> tuple[pd.DataFrame, pd.Series]:
    d = load_site("cleveland")
    return d[FEATURES], d["target"]


def load_all() -> pd.DataFrame:
    return pd.concat([load_site(s) for s in SITES], ignore_index=True)
