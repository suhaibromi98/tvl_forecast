"""Forecasting models and evaluation metrics.

Every model returns a forecast of TVL (in dollars) `horizon` days ahead.
  1. Naive             : TVL in 7 days = TVL today
  2. Moving average    : TVL in 7 days = average TVL of the last 7 days
  3. Linear regression : learns the 7-day change from the lag features (Ridge, scaled inputs)
  4. Random Forest     : same features, many decision trees averaged
  5. Gradient boosting : XGBoost if installed, otherwise scikit-learn's HistGradientBoosting
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import FEATURES

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


class NaiveModel:
    name = "Naive (no change)"
    kind = "baseline"

    def fit(self, train):
        return self

    def predict_tvl(self, df):
        return df["tvl"].to_numpy()


class MovingAverageModel:
    name = "Moving average (7d)"
    kind = "baseline"

    def fit(self, train):
        return self

    def predict_tvl(self, df):
        return df["ma7"].to_numpy()


class MLModel:
    """Wraps a scikit-learn regressor that predicts the log change, then converts it to dollars."""
    kind = "ML"

    def __init__(self, name, estimator):
        self.name, self.estimator = name, estimator

    def fit(self, train):
        self.estimator.fit(train[FEATURES].to_numpy(), train["target"].to_numpy())
        return self

    def predict_change(self, df):
        return self.estimator.predict(df[FEATURES].to_numpy())

    def predict_tvl(self, df):
        return df["tvl"].to_numpy() * np.exp(self.predict_change(df))


def make_models(seed: int = 42):
    if HAS_XGB:
        boosting = MLModel("XGBoost", XGBRegressor(
            n_estimators=400, max_depth=4, learning_rate=0.03, subsample=0.8,
            colsample_bytree=0.8, random_state=seed))
    else:
        boosting = MLModel("Gradient boosting", HistGradientBoostingRegressor(
            max_iter=400, max_depth=4, learning_rate=0.03, min_samples_leaf=50, random_state=seed))
    return [
        NaiveModel(),
        MovingAverageModel(),
        MLModel("Linear regression", make_pipeline(StandardScaler(), Ridge(alpha=1.0))),
        MLModel("Random Forest", RandomForestRegressor(
            n_estimators=300, max_depth=10, min_samples_leaf=20, n_jobs=-1, random_state=seed)),
        boosting,
    ]


def evaluate(actual, predicted, current):
    """MAE / RMSE in $ millions, MAPE in %, and direction accuracy (up vs down called correctly)."""
    actual, predicted, current = map(np.asarray, (actual, predicted, current))
    err = predicted - actual
    ape = np.abs(err) / actual
    true_dir = np.sign(actual - current)
    pred_dir = np.sign(predicted - current)
    moving = pred_dir != 0  # the naive model never predicts a move, so it has no direction score
    return {
        "MAE ($M)": np.mean(np.abs(err)) / 1e6,
        "RMSE ($M)": np.sqrt(np.mean(err ** 2)) / 1e6,
        "MAPE (%)": 100 * np.mean(ape),
        "Median APE (%)": 100 * np.median(ape),
        "Direction acc. (%)": 100 * np.mean(true_dir[moving] == pred_dir[moving]) if moving.any() else np.nan,
    }
