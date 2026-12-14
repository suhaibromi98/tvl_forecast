"""TVL forecasting with model comparison — runs entirely in the terminal.

Usage:
    python main.py                          # full run with default settings
    python main.py --horizon 14             # forecast 14 days ahead instead of 7
    python main.py --test-start 2024-07-01  # change where the test period begins
    python main.py --chain Solana           # extra detail for one chain
    python main.py --top 15 --no-color      # more chains in the tables, plain text
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import terminal as T  # noqa: E402
from data import dataset_summary, load_wide  # noqa: E402
from features import FEATURE_NAMES, FEATURES, build_features, time_split  # noqa: E402
from models import HAS_XGB, MLModel, evaluate, make_models  # noqa: E402

warnings.filterwarnings("ignore")
METRICS = ["MAE ($M)", "RMSE ($M)", "MAPE (%)", "Median APE (%)", "Direction acc. (%)"]
HIGHER_IS_BETTER = {"Direction acc. (%)"}


def parse_args():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description="Forecast blockchain TVL and compare models.")
    p.add_argument("--data", default=os.path.join(here, "data", "chain_tvl_history.csv"))
    p.add_argument("--horizon", type=int, default=7, help="days ahead to forecast (default 7)")
    p.add_argument("--test-start", default="2025-01-01", help="first day of the test period")
    p.add_argument("--top", type=int, default=10, help="how many chains to show in tables")
    p.add_argument("--chain", default=None, help="show extra detail for one chain")
    p.add_argument("--out", default=os.path.join(here, "outputs"), help="folder for CSV outputs")
    p.add_argument("--no-color", action="store_true")
    return p.parse_args()


def fmt_metric(name, value, best):
    if pd.isna(value):
        return T.dim("n/a")
    s = f"{value:,.1f}" if "$M" in name else f"{value:.2f}"
    return T.green(T.bold(s + " *")) if np.isclose(value, best) else s + "  "


def main():
    args = parse_args()
    if args.no_color:
        T.set_color(False)
    os.makedirs(args.out, exist_ok=True)
    h = args.horizon
    t0 = time.time()

    T.header(f"TVL FORECASTING — {h}-day-ahead forecasts, 5 models compared")

    # ------------------------------------------------------------------ 1. data
    T.section(1, "Loading the dataset")
    wide = load_wide(args.data)
    s = dataset_summary(wide)
    T.info("File", os.path.basename(args.data))
    T.info("Chains", s["chains"])
    T.info("Date range", f"{s['first_date']} to {s['last_date']} ({s['days']:,} days)")
    T.info("Chain-day observations", f"{s['rows']:,}")
    T.info("Total TVL on last day", T.money(s["total_tvl_now"]))
    T.info("Largest chain", f"{s['largest_chain']} ({s['largest_share']:.0%} of all TVL)")

    # ------------------------------------------------------------------ 2. features + split
    T.section(2, "Building features and splitting by time")
    df = build_features(wide, horizon=h)
    train, test = time_split(df, args.test_start, horizon=h)
    T.info("Features per chain-day", f"{len(FEATURES)} (lags: 1/3/7/14/30 days, rolling 7/30-day windows)")
    T.info("Target", f"change in TVL over the next {h} days")
    T.info("Training rows", f"{len(train):,}  ({train.date.min().date()} to {train.date.max().date()})")
    T.info("Gap (no rows used)", f"{h} days before the test period, so no training target sees test data")
    T.info("Test rows", f"{len(test):,}  ({test.date.min().date()} to {test.date.max().date()})")
    T.info("Chains in test period", test.chain.nunique())
    if not HAS_XGB:
        T.info("Note", T.dim("xgboost not installed -> using scikit-learn gradient boosting"))

    # ------------------------------------------------------------------ 3. training
    T.section(3, "Training models")
    models = make_models()
    preds = {}
    for m in models:
        start = time.time()
        m.fit(train)
        preds[m.name] = m.predict_tvl(test)
        tag = T.dim("(baseline, no training)") if m.kind == "baseline" else T.dim(f"({time.time() - start:.1f}s)")
        print(f"  {T.green('✓')} {m.name:<22} {tag}")

    # ------------------------------------------------------------------ 4. overall results
    T.section(4, f"Results on the test period ({args.test_start} onward, {len(test):,} forecasts)")
    results = pd.DataFrame({name: evaluate(test.tvl_future, p, test.tvl) for name, p in preds.items()}).T
    best = {k: (results[k].max() if k in HIGHER_IS_BETTER else results[k].min()) for k in METRICS}
    naive_mape = results.loc["Naive (no change)", "MAPE (%)"]
    rows = []
    for name, r in results.iterrows():
        row = {"Model": name}
        row.update({k: fmt_metric(k, r[k], best[k]) for k in METRICS})
        gain = 100 * (naive_mape - r["MAPE (%)"]) / naive_mape
        row["vs naive (MAPE)"] = T.dim("—") if name.startswith("Naive") else T.signed_pct(gain)
        rows.append(row)
    T.table(rows, ["Model"] + METRICS + ["vs naive (MAPE)"])
    print(T.dim("  * = best in column.  MAE/RMSE are in $ millions and dominated by the biggest chains;"))
    print(T.dim("    MAPE (average % error) treats every chain equally. 'vs naive' > 0 means the model beat 'no change'."))

    ml_names = [m.name for m in models if m.kind == "ML"]
    best_ml = results.loc[ml_names, "MAPE (%)"].idxmin()
    best_overall = results["MAPE (%)"].idxmin()
    print()
    if best_overall in ml_names:
        print(f"  {T.bold('Winner:')} {T.green(best_overall)} has the lowest average % error.")
    else:
        print(f"  {T.bold('Winner:')} {T.yellow(best_overall)} — the simple baseline was not beaten on average % error.")
        print(f"  Best ML model: {best_ml}.")

    # ------------------------------------------------------------------ 5. per-chain errors
    T.section(5, f"Average % error by chain (top {args.top} chains by current TVL)")
    last_tvl = wide.ffill().iloc[-1].sort_values(ascending=False)
    top_chains = [c for c in last_tvl.index if c in set(test.chain)][: args.top]
    show = ["Naive (no change)", "Moving average (7d)"] + ml_names
    rows = []
    per_chain = []
    for chain in top_chains:
        mask = (test.chain == chain).to_numpy()
        actual = test.tvl_future.to_numpy()[mask]
        errs = {n: 100 * np.mean(np.abs(preds[n][mask] - actual) / actual) for n in show}
        winner = min(errs, key=errs.get)
        row = {"Chain": chain}
        for n in show:
            short = n.replace(" (no change)", "").replace(" (7d)", "").replace("Linear regression", "Linear")
            row[short] = T.green(T.bold(f"{errs[n]:.2f}")) if n == winner else f"{errs[n]:.2f}"
        row["Best"] = winner.replace(" (no change)", "").replace(" (7d)", "")
        rows.append(row)
        per_chain.append({"chain": chain, **{n: errs[n] for n in show}, "best_model": winner})
    T.table(rows, list(rows[0].keys()), left=("Chain", "Best"))
    wins = pd.Series([r["best_model"] for r in per_chain]).value_counts()
    print(T.dim("  Lowest error per chain in green. Wins: " + ", ".join(f"{k} {v}" for k, v in wins.items())))

    # ------------------------------------------------------------------ 6. feature importance
    T.section(6, "What the Random Forest relies on (feature importance)")
    rf = next(m for m in models if m.name == "Random Forest")
    imp = pd.Series(rf.estimator.feature_importances_, index=FEATURES).sort_values(ascending=False)
    for feat, val in imp.head(8).items():
        print(f"  {FEATURE_NAMES[feat]:<28} {T.bar(val, imp.max())} {val:6.1%}")

    # ------------------------------------------------------------------ 7. optional chain detail
    if args.chain:
        T.section(7, f"Detail: {args.chain} — last 8 test forecasts by {best_ml}")
        g = test[test.chain == args.chain]
        if g.empty:
            print(T.yellow(f"  '{args.chain}' has no test data. Chains: {', '.join(sorted(test.chain.unique()))}"))
        else:
            idx = np.flatnonzero((test.chain == args.chain).to_numpy())[-8:]
            rows = []
            for i in idx:
                r = test.iloc[i]
                p = preds[best_ml][i]
                rows.append({"Forecast made": str(r.date.date()), "TVL then": T.money(r.tvl),
                             f"Forecast (+{h}d)": T.money(p), "Actual": T.money(r.tvl_future),
                             "Error": f"{100 * (p - r.tvl_future) / r.tvl_future:+.1f}%"})
            T.table(rows, list(rows[0].keys()), left=("Forecast made",))

    # ------------------------------------------------------------------ 8. forecast from the latest data
    step = 8 if args.chain else 7
    T.section(step, "Forecast from the latest data")
    final = next(m for m in make_models() if m.name == best_ml)
    labelled = df.dropna(subset=["target"])
    final.fit(labelled)  # retrain on everything we know
    last_day = df.date.max()
    latest = df[df.date == last_day]
    latest = latest[latest.chain.isin(top_chains)].set_index("chain").loc[[c for c in top_chains if c in set(latest.chain)]].reset_index()
    change = final.predict_change(latest)
    forecast = latest.tvl.to_numpy() * np.exp(change)
    target_day = (last_day + pd.Timedelta(days=h)).date()
    print(f"  Model: {T.bold(best_ml)} retrained on all {len(labelled):,} labelled rows.")
    print(f"  Data ends {last_day.date()} -> forecasting TVL on {T.bold(target_day)}\n")
    rows, fc_rows = [], []
    for chain, now, fc, ch in zip(latest.chain, latest.tvl, forecast, change):
        pct = 100 * (np.exp(ch) - 1)
        arrow = T.green("▲") if pct > 0.5 else T.red("▼") if pct < -0.5 else T.dim("▬")
        rows.append({"Chain": chain, "TVL now": T.money(now), f"Forecast {target_day}": T.money(fc),
                     "Change": T.signed_pct(pct), "": arrow})
        fc_rows.append({"chain": chain, "tvl_now": now, "forecast_date": target_day, "forecast_tvl": fc, "change_pct": pct})
    T.table(rows, list(rows[0].keys()), left=("Chain", ""))
    typical = results.loc[best_ml, "Median APE (%)"]
    print(T.dim(f"  Typical error of this model on the test period: about ±{typical:.1f}% (median). Not financial advice."))

    # ------------------------------------------------------------------ save
    results.round(4).to_csv(os.path.join(args.out, "model_results.csv"))
    pd.DataFrame(per_chain).round(4).to_csv(os.path.join(args.out, "per_chain_mape.csv"), index=False)
    imp.rename("importance").round(4).to_csv(os.path.join(args.out, "feature_importance.csv"))
    pd.DataFrame(fc_rows).round(2).to_csv(os.path.join(args.out, "forecast_next.csv"), index=False)
    test_out = test[["chain", "date", "tvl", "tvl_future"]].copy()
    for n, p in preds.items():
        test_out[n] = p
    test_out.round(2).to_csv(os.path.join(args.out, "test_predictions.csv"), index=False)

    print()
    print(T.cyan("=" * T.WIDTH))
    print(f"  Done in {time.time() - t0:.1f}s. CSV files saved to {os.path.relpath(args.out)}/")
    print(T.cyan("=" * T.WIDTH))


if __name__ == "__main__":
    main()
