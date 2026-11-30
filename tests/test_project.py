import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.data import FEATURES, load_cleveland, load_site
from src.evaluation import corrected_ttest, ece, pick_threshold, sens_spec
from src.preprocessing import make_logreg
from src.validation import ValidationError, validate_patient

ROOT = Path(__file__).resolve().parents[1]
GOOD = {"age": 60, "trestbps": 140, "chol": 250, "thalach": 120, "oldpeak": 2.0, "sex": 1, "cp": 4,
        "fbs": 0, "restecg": 2, "exang": 1, "slope": 2, "ca": 2, "thal": 7}


def test_data_shape():
    d = load_site("cleveland")
    assert d.shape[0] == 303 and d[FEATURES + ["num"]].shape[1] == 14
    X, y = load_cleveland()
    assert list(X.columns) == FEATURES and set(y) == {0, 1}


def test_zero_chol_is_nan():
    assert load_site("switzerland")["chol"].isna().all()


def test_pipeline_fit_predict_no_warning():
    X, y = load_cleveland()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p = make_logreg().fit(X, y).predict_proba(X)[:, 1]
    assert p.shape == (303,) and ((p >= 0) & (p <= 1)).all()


def test_saved_model_loads_and_predicts():
    m = joblib.load(ROOT / "model" / "heart_logreg.joblib")
    X, _ = load_cleveland()
    assert m.predict_proba(X.iloc[:5]).shape == (5, 2)


def test_validation_rejects_bad_code():
    with pytest.raises(ValidationError, match="cp=9"):
        validate_patient({**GOOD, "cp": 9})
    with pytest.raises(ValidationError):
        validate_patient({**GOOD, "age": -3})


def test_validation_warns_out_of_range_and_missing():
    _, w = validate_patient({**GOOD, "chol": 600})
    assert any("chol" in x for x in w)
    c, w = validate_patient({k: v for k, v in GOOD.items() if k != "chol"})
    assert c["chol"] is None and any("eksik" in x for x in w)


def test_threshold_logic():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    p = np.array([.1, .2, .3, .6, .4, .5, .7, .9])
    assert sens_spec(y, p, 0.5) == (0.75, 0.75)
    t = pick_threshold(y, p, 1.0)
    assert sens_spec(y, p, t)[0] == 1.0 and t == 0.4


def test_ece_perfect_and_ttest_degenerate():
    assert ece(np.array([0, 1]), np.array([0.0, 1.0 - 1e-9])) < 1e-6
    assert corrected_ttest(np.zeros(25), 242, 61) == (0.0, 1.0)


def test_model_card_consistent():
    card = json.loads((ROOT / "model" / "model_card.json").read_text(encoding="utf-8"))
    assert card["features"] == FEATURES
    t = card["thresholds"]
    assert t["screening_sens90"]["threshold"] < t["balanced_0.50"]["threshold"]
    assert t["screening_sens90"]["sensitivity_nested"] > t["balanced_0.50"]["sensitivity_nested"]
    assert 0.8 < card["cv_auc_oof"] < 1 and "tibbi cihaz degildir" in card["warning"]
    m = joblib.load(ROOT / "model" / "heart_logreg.joblib")
    p = m.predict_proba(pd.DataFrame([GOOD])[card["features"]])[0, 1]
    assert 0 <= p <= 1
