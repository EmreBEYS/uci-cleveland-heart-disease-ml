"""Degerlendirme: OOF tahmin, bootstrap CI, ECE, esik metrikleri, duzeltilmis t-testi."""
import json
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, log_loss,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict

RESULTS = Path(__file__).resolve().parents[1] / "results"
THRESHOLDS = np.round(np.linspace(0.05, 0.95, 91), 2)


def save_json(obj, name: str):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=float), encoding="utf-8")


def save_csv(df, name: str):
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / name, index=False)


def oof_proba(model, X, y, seed=42, n_splits=5):
    cv = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    return cross_val_predict(clone(model), X, y, cv=cv, method="predict_proba")[:, 1]


def ece(y, p, bins=10):
    y, p = np.asarray(y), np.asarray(p)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def boot_ci(y, p, fn, n=2000, seed=42):
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) > 1:
            v.append(fn(y[i], p[i]))
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float(lo), float(hi)


def sens_spec(y, p, t):
    y, p = np.asarray(y), np.asarray(p)
    sens = ((p >= t) & (y == 1)).sum() / max((y == 1).sum(), 1)
    spec = ((p < t) & (y == 0)).sum() / max((y == 0).sum(), 1)
    return float(sens), float(spec)


def metric_table(y, p, t=0.5):
    """Tum metrikler (nokta tahmin, %95 bootstrap CI)."""
    y, p = np.asarray(y), np.asarray(p)
    pred = (p >= t).astype(int)
    fns = {
        "roc_auc": roc_auc_score,
        "avg_precision": average_precision_score,
        "log_loss": lambda a, b: log_loss(a, np.clip(b, 1e-6, 1 - 1e-6)),
        "brier": brier_score_loss,
        "ece": ece,
        "accuracy": lambda a, b: float(((b >= t) == a).mean()),
        "precision": lambda a, b: precision_score(a, (b >= t).astype(int), zero_division=0),
        "recall": lambda a, b: recall_score(a, (b >= t).astype(int), zero_division=0),
        "f1": lambda a, b: f1_score(a, (b >= t).astype(int), zero_division=0),
    }
    out = {}
    for k, fn in fns.items():
        lo, hi = boot_ci(y, p, fn)
        out[k] = {"value": float(fn(y, p)), "ci_lo": lo, "ci_hi": hi}
    out["_n_pred_pos"] = int(pred.sum())
    return out


def pick_threshold(y, p, target_sens=0.90):
    """Duyarlilik >= hedef olan en yuksek esik."""
    ok = [t for t in THRESHOLDS if sens_spec(y, p, t)[0] >= target_sens]
    return float(max(ok)) if ok else float(THRESHOLDS.min())


def corrected_ttest(d, n_train, n_test):
    """Nadeau-Bengio duzeltmeli tekrarli CV t-testi; d: fold farklari."""
    d = np.asarray(d)
    k = len(d)
    if d.var(ddof=1) == 0:
        return 0.0, 1.0
    t = d.mean() / np.sqrt((1 / k + n_test / n_train) * d.var(ddof=1))
    return float(t), float(2 * stats.t.sf(abs(t), k - 1))


def paired_fold_scores(models: dict, X, y, n_splits=5, n_repeats=5, seed=7, score=roc_auc_score):
    """Her model icin ayni katlarda skor listesi (t-testi icin)."""
    rcv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    out = {k: [] for k in models}
    for tr, te in rcv.split(X, y):
        for k, m in models.items():
            mm = clone(m).fit(X.iloc[tr], y.iloc[tr] if hasattr(y, "iloc") else y[tr])
            yt = y.iloc[te] if hasattr(y, "iloc") else y[te]
            out[k].append(score(yt, mm.predict_proba(X.iloc[te])[:, 1]))
    return {k: np.array(v) for k, v in out.items()}


def boot_mean_ci(v, n=2000, seed=42):
    """Ikili (0/1) vektorun ortalamasi icin bootstrap %95 CI (duyarlilik/ozgulluk icin)."""
    v = np.asarray(v, float)
    rng = np.random.default_rng(seed)
    m = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return tuple(float(x) for x in np.percentile(m, [2.5, 97.5]))
