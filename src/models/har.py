"""Model A: HAR-style regressions for log realized volatility.

    log RV(t+1..t+h) = b0 + b_d log RV_d + b_w log RV_w + b_m log RV_m + gamma'Z_t + e

Z is the set of extra predictors (VIX, leverage terms, IV, ...). The target is
log vol, so a forecast in vol units needs the lognormal bias correction
exp(mu + s^2/2), where s^2 is the in-sample residual variance.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LassoCV, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class LogVolRegressor:
    """Wraps an estimator fitted on log vol and adds bias-corrected vol forecasts."""

    def __init__(self, kind: str = "ols", alpha: float = 1.0):
        self.kind, self.alpha = kind, alpha

    def _make(self):
        if self.kind == "ols":
            return None
        if self.kind == "ridge":
            return make_pipeline(StandardScaler(), Ridge(alpha=self.alpha))
        if self.kind == "lasso":
            return make_pipeline(StandardScaler(), LassoCV(cv=5, n_alphas=30, max_iter=5000))
        raise ValueError(self.kind)

    def fit(self, X: pd.DataFrame, y: pd.Series):
        self.cols = list(X.columns)
        if self.kind == "ols":
            self.res_ = sm.OLS(y.values, sm.add_constant(X.values, has_constant="add")).fit()
            resid = self.res_.resid
        else:
            self.est_ = self._make().fit(X.values, y.values)
            resid = y.values - self.est_.predict(X.values)
        self.s2_ = float(np.var(resid, ddof=X.shape[1] + 1))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.cols].values
        if self.kind == "ols":
            return self.res_.predict(sm.add_constant(X, has_constant="add"))
        return self.est_.predict(X)

    def predict_vol(self, X: pd.DataFrame) -> np.ndarray:
        return np.exp(self.predict(X) + 0.5 * self.s2_)


def fit_hac(df: pd.DataFrame, features: list[str], target: str = "y_log_rv", lags: int = 5):
    """Full-sample OLS with Newey-West standard errors (for inference tables).

    The h-day targets overlap, so residuals are autocorrelated up to h-1 lags.
    Plain OLS standard errors would be too small.
    """
    d = df[features + [target]].dropna()
    X = sm.add_constant(d[features])
    return sm.OLS(d[target], X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})


def vif(df: pd.DataFrame, features: list[str]) -> pd.Series:
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    X = sm.add_constant(df[features].dropna())
    return pd.Series([variance_inflation_factor(X.values, i) for i in range(1, X.shape[1])],
                     index=features, name="VIF")
