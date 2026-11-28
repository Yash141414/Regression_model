"""Model B: direction of the next h-day Nifty return.

Two views of the same question:
  * Ridge regression on the h-day log return (magnitude + sign)
  * Logistic regression on 1{return > 0}   (probability, used for strike tilt)

Expect weak results: an out-of-sample R^2 near zero and a hit rate of 50-55%.
The strategy only uses this model when its probability is far from 0.5.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class ReturnRidge:
    def __init__(self, alpha: float = 10.0):
        self.alpha = alpha

    def fit(self, X: pd.DataFrame, y: pd.Series):
        self.cols = list(X.columns)
        self.est_ = make_pipeline(StandardScaler(), Ridge(alpha=self.alpha)).fit(X.values, y.values)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.est_.predict(X[self.cols].values)


class UpProbability:
    def __init__(self, C: float = 0.1):
        self.C = C

    def fit(self, X: pd.DataFrame, y: pd.Series):
        self.cols = list(X.columns)
        self.est_ = make_pipeline(StandardScaler(),
                                  LogisticRegression(C=self.C, max_iter=1000)).fit(X.values, y.values)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.est_.predict_proba(X[self.cols].values)[:, 1]
