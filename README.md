# TVL Forecasting with Model Comparison

Forecasts the Total Value Locked (TVL) of 25 blockchains **7 days ahead** and compares
five models. All results print in the terminal so apparently no web server or browser is needed.

## Quick start

```bash
pip install -r requirements.txt
python main.py
```

Takes about 15 seconds. Options:

| Command | What it does |
|---|---|
| `python main.py` | It runs Fully with default settings |
| `python main.py --horizon 14` | It shows the forecast of 14 days ahead instead of 7 |
| `python main.py --test-start 2024-07-01` | It starts the test period on a different date |
| `python main.py --chain Solana` | It adds on a detail table for one chain |
| `python main.py --top 15` | It shows us more chains in the tables |
| `python main.py --no-color` | It gives us plain text (for saving or copying output) |

## Project structure

```
tvl_forecast/
├── main.py              # It runs everything and prints the results
├── requirements.txt
├── data/
│   └── chain_tvl_history.csv   # It is the daily TVL per chain (date, chain, tvl_usd)
├── src/
│   ├── data.py          # It loads, reshapes and cleans the data 
│   ├── features.py      # lag features, rolling windows, target and time split features are implemented here 
│   ├── models.py        # 5 models + evaluation metrics
│   └── terminal.py      # table / colour / bar-chart helpers
└── outputs/             # CSV files written on every run + a sample terminal output
```

## Method

**1. Data cleaning.** The data is reshaped to one column per chain. Short gaps (up to 7 days)
are filled forward and each chain's early period before it held $1M is removed and days with
less than $10M TVL are excluded because tiny values give misleading percentage changes.

**2. Target.** The model predicts the *change* in TVL over the next 7 days
(`log(TVL[t+7]) − log(TVL[t])`) instead of the dollar value. This lets a single model learn
from every chain whatever its size. The predicted change is converted back to dollars for evaluation.

**3. Features (13 per chain-day and all using only past data).**
- Lag features is basically it tells us the TVL change over the last 1, 3, 7, 14 and 30 days
- Rolling windows is bascially a gap to the 7- and 30-day moving average and 7- and 30-day volatility
- Drop from the 30-day high, chain size, chain age and the whole market's 7-day change

**4. Time-based split (no shuffling).**
- Training is done up to 24 Dec 2024
- Gap is a 7 days left out period time so no training target overlaps the test period
- The test is done from 1 Jan 2025 to 23 Oct 2026 (13,307 forecasts across 25 chains)

**5. Models.**

| Model | How it forecasts |
|---|---|
| Naive | TVL in 7 days = TVL today |
| Moving average | TVL in 7 days = average of the last 7 days |
| Linear regression | Ridge regression on the scaled features |
| Random Forest | 300 trees, max depth 10 |
| Gradient boosting | XGBoost if installed, otherwise scikit-learn HistGradientBoosting |

**6. Metrics.**
- MAE / RMSE (in $ millions) which is dominated by the largest chains
- MAPE and median absolute % error is a treat every chain equally
- Direction accuracy bacially shares of forecasts that called "up" or "down" correctly

## Results (7-day horizon and test period 2025-01-01 onward)

| Model | MAE ($M) | RMSE ($M) | MAPE | Median APE | Direction acc. |
|---|---|---|---|---|---|
| **Naive (no change)** | **255.5** | **958.4** | **7.52%** | **4.25%** | n/a |
| Moving average (7d) | 291.1 | 1,050.6 | 8.77% | 5.05% | 49.8% |
| Linear regression | 262.7 | 970.9 | 7.87% | 4.49% | 51.7% |
| Random Forest | 268.1 | 989.6 | 7.89% | 4.46% | 52.4% |
| Gradient boosting | 271.4 | 1,003.0 | 7.96% | 4.53% | **52.6%** |

**Findings**
- The naive "no change" forecast has the lowest error overall. Over one week TVL behaves
  close to a random walk so last week's value is a strong forecast.
- The machine-learning models come within about 5% of the naive error and call the direction
  correctly 52–53% of the time slightly better than a coin flip.
- Linear regression beats the naive model on 3 of the 10 largest chains (Hyperliquid L1,
  Robinhood Chain, Monad). These are newer and faster-moving chains whose trends carry on for a few days.
- The Random Forest relies most on the gap to the 30-day average and a 30-day volatility and the 14-day change.
- At a 14-day horizon all errors grow (naive MAPE 11.3%) and the naive model still leads.

The full printed output of a run is in `outputs/sample_terminal_output.txt`.

## Output files (`outputs/`)

| File | Contents |
|---|---|
| `model_results.csv` | It has all metrics for every model |
| `per_chain_mape.csv` | It shows the average % error of each model for the top chains |
| `feature_importance.csv` | It tells us the Random Forest feature importances to us |
| `test_predictions.csv` | It has every test-period forecast from every model alongside the actual value |
| `forecast_next.csv` | It has the forecast data from the most recent data |
| `sample_terminal_output.txt` | It printed output of a default run |

## Limitations

- TVL is measured in US dollars so it moves with token prices as well as deposits and withdrawals.
- Sudden events (hacks, collapses) can't be predicted from past TVL alone.
- Forecasts are statistical estimates for study purposes, not financial advice.
