# Euro Growth Portfolio: interactive backtest

Streamlit app for the group assignment in 2270 Financial Modeling (Nova SBE, 2026/2027).

**Open the app here:** https://simulationgrowthrepository-9epqy5qoeq6wfea9s3zrax.streamlit.app/

That link is all you need to use the app. Nothing has to be installed. The app is designed for light mode: if it
appears dark, open the menu at the top right of the app, choose Settings and select the light theme.

## What the app does

It backtests a four-fund portfolio for a young euro-area investor and compares it with the MSCI World index.
The starting settings are the strategy in our investor prospectus:

| Asset | Fund (Xetra, EUR) | Weight |
|---|---|---|
| US equities | iShares Core S&P 500 (SXR8) | 50% |
| European equities | Xtrackers STOXX Europe 600 (XSX6) | 30% |
| Euro government bonds | Xtrackers II Eurozone Government Bond (XGLE) | 15% |
| Gold | Xetra-Gold (4GLD) | 5% |

Benchmark: iShares Core MSCI World (EUNL).

The user can change:

- the share invested in equities,
- the rebalancing rule (annual, quarterly, or none),
- the trading cost,
- quarterly contributions or a single lump sum,
- the amount saved each quarter, in euros,
- whether growth is shown before or after inflation,
- the sample period.

The page then shows, for the chosen settings:

- the portfolio weights and a plain-language summary of the result,
- the growth of 1 euro against the benchmark,
- what the chosen amount would have become in euros, next to the money paid in,
- the performance measures side by side (average return, volatility, worst fall, Sharpe ratio, beta, alpha,
  information ratio),
- how deep the falls were, and the return in each calendar year,
- how far the equity share drifted and what trading cost.

With the inflation switch on, growth and the average return are restated in real terms using actual euro-area
consumer prices, with cash shown for comparison.

The page has three tabs: what happened in 2011 to 2025, what the chosen amount would have become in euros, and
the next 20 years. The last one simulates 20 years of quarterly saving (Monte Carlo, 10,000 paths, the same method and
random seed as the notebook). The user sets the amount saved, a lower average return if they want to be
cautious, and an inflation rate to restate the result in today's money.

## Consistency with the notebook

`simulate` and `performance` in `app.py` are the same functions as in the group notebook, and the data are
prepared in the same way. With the starting settings the app reproduces Table 1 of the prospectus.
To compare every daily return, open "Check these results against the notebook" in the app, download the CSV
and pass it to `check_app(...)` in the notebook.

## Run it on your own computer (optional)

This is only for people who want to run the code themselves. To simply use the app, open the link at the top
of this page.

You need Python 3.10 or newer.

```bash
git clone <this repository's URL>
cd <repository folder>
pip install -r requirements.txt
streamlit run app.py
```

While that last command is running, the app is available in your browser at the address `localhost:8501`.
That address only works on the computer that is running the command. It is not a public link.

## Files

| File | Purpose |
|---|---|
| `app.py` | The app: data download, backtest and page layout |
| `requirements.txt` | Python packages the app needs |
| `.streamlit/config.toml` | Colours and fonts of the app |
| `prices_snapshot.csv` | Copy of the Yahoo Finance prices, used only if the live download fails |
| `rf_snapshot.csv` | Copy of the FRED risk-free rate, used only if the live download fails |
| `hicp_snapshot.csv` | Copy of the FRED consumer price index, used only if the live download fails |

## Data

- Prices: Yahoo Finance through the `yfinance` package, daily closes adjusted for splits and distributions.
- Risk-free rate: euro-area 3-month interbank rate from FRED (series `IR3TIB01EZM156N`).
- Inflation: euro-area Harmonised Index of Consumer Prices (HICP), all items, from FRED (series `CP0000EZ19M086NEST`).

The app downloads all three when it starts. Yahoo Finance sometimes refuses requests from cloud servers, so the
repository holds a snapshot of the same data as a fallback. The footer of the app says which source was used.

## Disclaimer

Educational project. Not investment advice. Past performance does not predict future returns.
