"""Feature engineering: lag features and rolling windows.

Every feature for day t uses only data up to and including day t.
The target is the log change in TVL over the next `horizon` days:
    target = log(TVL[t + h]) - log(TVL[t])
Predicting the change (not the dollar amount) lets one model learn from every chain,
whether it holds $50M or $50B. The predicted change is converted back to dollars later.
"""
import numpy as np
import pandas as pd

from data import MIN_TVL

LAGS = [1, 3, 7, 14, 30]   # how much TVL changed over the last N days
WINDOWS = [7, 30]          # rolling windows for averages and volatility

FEATURES = (
    [f"ret_{l}d" for l in LAGS]
    + [f"ma{w}_gap" for w in WINDOWS]
    + [f"vol_{w}d" for w in WINDOWS]
    + ["drawdown_30d", "log_tvl", "log_age", "market_ret_7d"]
)

FEATURE_NAMES = {
    "ret_1d": "Change, last 1 day", "ret_3d": "Change, last 3 days", "ret_7d": "Change, last 7 days",
    "ret_14d": "Change, last 14 days", "ret_30d": "Change, last 30 days",
    "ma7_gap": "Gap to 7-day average", "ma30_gap": "Gap to 30-day average",
    "vol_7d": "Volatility, 7 days", "vol_30d": "Volatility, 30 days",
    "drawdown_30d": "Drop from 30-day high", "log_tvl": "Chain size (log TVL)",
    "log_age": "Chain age", "market_ret_7d": "Whole market, last 7 days",
}


def build_features(wide: pd.DataFrame, horizon: int = 7) -> pd.DataFrame:
    log_tvl = np.log(wide)
    daily_ret = log_tvl.diff()
    market = np.log(wide.sum(axis=1, min_count=1))
    frames = []

    for chain in wide.columns:
        s, l, r = wide[chain], log_tvl[chain], daily_ret[chain]
        if s.dropna().empty:
            continue
        f = pd.DataFrame(index=wide.index)
        f["chain"] = chain
        f["date"] = wide.index
        f["tvl"] = s

        # Lag features: past changes over different look-back windows
        for lag in LAGS:
            f[f"ret_{lag}d"] = l - l.shift(lag)

        # Rolling-window features
        for w in WINDOWS:
            ma = s.rolling(w, min_periods=w // 2).mean()
            f[f"ma{w}_gap"] = np.log(s / ma)                        # above/below its moving average
            f[f"vol_{w}d"] = r.rolling(w, min_periods=w // 2).std()   # how jumpy it has been
        f["ma7"] = s.rolling(7, min_periods=4).mean()               # used by the moving-average baseline
        f["drawdown_30d"] = l - l.rolling(30, min_periods=10).max()
        f["log_tvl"] = l
        f["log_age"] = np.log1p((wide.index - s.first_valid_index()).days.to_numpy().clip(min=0))
        f["market_ret_7d"] = market - market.shift(7)

        # Target: change over the next `horizon` days (NaN for the most recent days)
        f["target"] = l.shift(-horizon) - l
        f["tvl_future"] = s.shift(-horizon)
        frames.append(f[s.notna().values])

    out = pd.concat(frames, ignore_index=True)
    out = out[out.tvl >= MIN_TVL]
    out = out.dropna(subset=FEATURES)
    # A brand-new chain can show +1000% "growth" in its first days; cap extreme values
    change_cols = [f for f in FEATURES if f not in ("log_tvl", "log_age")]
    out[change_cols] = out[change_cols].clip(-5, 5)
    return out.reset_index(drop=True)


def time_split(df: pd.DataFrame, test_start: str, horizon: int = 7):
    """Split by date, never randomly. Training stops `horizon` days before the test period
    so that no training target looks into the test period."""
    test_start = pd.Timestamp(test_start)
    train_end = test_start - pd.Timedelta(days=horizon)
    labelled = df.dropna(subset=["target"])
    train = labelled[labelled.date < train_end]
    test = labelled[labelled.date >= test_start]
    return train, test
