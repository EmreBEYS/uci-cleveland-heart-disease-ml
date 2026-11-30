"""Ordinal siniflandirma: Frank & Hall kumulatif ikili LogReg (P(y>k)) ve statsmodels OrderedModel sarmalayici."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression


class FrankHallLogReg(BaseEstimator, ClassifierMixin):
    """K sinif icin K-1 ikili model: P(y>k). Sinif olasiliklari farklardan turetilir."""

    def __init__(self, C=0.1):
        self.C = C

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.arange(y.max() + 1)
        self.models_ = [LogisticRegression(C=self.C, max_iter=5000).fit(X, (y > k).astype(int)) for k in self.classes_[:-1]]
        return self

    def cumulative(self, X):
        g = np.column_stack([m.predict_proba(X)[:, 1] for m in self.models_])
        return np.minimum.accumulate(g, axis=1)          # P(y>k) azalan olmali

    def predict_proba(self, X):
        g = self.cumulative(X)
        n = g.shape[0]
        full = np.hstack([np.ones((n, 1)), g, np.zeros((n, 1))])
        p = np.clip(full[:, :-1] - full[:, 1:], 1e-9, None)
        return p / p.sum(1, keepdims=True)

    def predict(self, X):
        return self.predict_proba(X).argmax(1)

    def binary_score(self, X):
        return self.cumulative(X)[:, 0]                   # P(y>0)


class OrderedLogit(BaseEstimator, ClassifierMixin):
    """statsmodels OrderedModel (logit, regularizasyonsuz). Girdi: drop='first' one-hot'li sayisal matris."""

    def fit(self, X, y):
        from statsmodels.miscmodels.ordinal_model import OrderedModel
        X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
        y = np.asarray(y)
        self.classes_ = np.arange(y.max() + 1)
        self.res_ = OrderedModel(y, X, distr="logit").fit(method="bfgs", disp=False, maxiter=500)
        return self

    def predict_proba(self, X):
        X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
        return np.asarray(self.res_.model.predict(self.res_.params, exog=X))

    def predict(self, X):
        return self.predict_proba(X).argmax(1)

    def binary_score(self, X):
        return 1 - self.predict_proba(X)[:, 0]
