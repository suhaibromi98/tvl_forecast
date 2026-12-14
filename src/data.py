"""Load and clean the chain TVL dataset."""
import numpy as np
import pandas as pd

MIN_TVL = 10e6  # ignore days when a chain holds less than $10M (tiny values are noisy)


def load_wide(path: str) -> pd.DataFrame:
    """Return a table with one row per day and one column per chain (TVL in USD)."""
    df = pd.read_csv(path, parse_dates=["date"])
    wide = df.pivot_table(index="date", columns="chain", values="tvl_usd", aggfunc="last")
    wide = wide.asfreq("D").ffill(limit=7)  # fill short gaps only

    # Remove each chain's early period before it held any real money
    for chain in wide.columns:
        live = wide[chain][wide[chain] >= 1e6]
        if live.empty:
            wide[chain] = np.nan
        else:
            wide.loc[: live.index[0] - pd.Timedelta(days=1), chain] = np.nan
    return wide


def dataset_summary(wide: pd.DataFrame) -> dict:
    last = wide.ffill().iloc[-1]
    return {
        "chains": wide.shape[1],
        "first_date": wide.index.min().date(),
        "last_date": wide.index.max().date(),
        "days": wide.shape[0],
        "rows": int(wide.notna().sum().sum()),
        "total_tvl_now": float(last.sum()),
        "largest_chain": last.idxmax(),
        "largest_share": float(last.max() / last.sum()),
    }
