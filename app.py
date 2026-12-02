"""Euro Growth Portfolio: interactive backtest.

Streamlit app for the 2270 Financial Modeling group assignment.
The calculations (simulate, performance) are the same as in the group notebook,
so the default settings reproduce the notebook's results.

Run locally with:  streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

# ----------------------------------------------------------------------------
# Fixed assumptions (identical to the notebook)
# ----------------------------------------------------------------------------
START = "2011-01-01"
END = "2025-12-31"
DOWNLOAD_START = "2010-12-01"   # one extra month, so the first return of 2011 can be computed
DOWNLOAD_END = "2026-01-01"     # yfinance does not include the end date itself
PERIODS_PER_YEAR = 252
CONTRIBUTION = 1.0

ASSETS = {
    "SXR8.DE": "US equities (S&P 500)",
    "XSX6.DE": "European equities (STOXX Europe 600)",
    "XGLE.DE": "Euro government bonds",
    "4GLD.DE": "Gold",
}
BENCHMARK = "EUNL.DE"
TICKERS = list(ASSETS) + [BENCHMARK]
EQUITY = ["SXR8.DE", "XSX6.DE"]
DEFAULT_WEIGHTS = pd.Series({"SXR8.DE": 0.50, "XSX6.DE": 0.30, "XGLE.DE": 0.15, "4GLD.DE": 0.05})
DEFAULT_EQUITY_SHARE = 80
DEFAULT_COST_PCT = 0.10
RF_SERIES = "IR3TIB01EZM156N"   # euro-area 3-month interbank rate, % a year, monthly (OECD via FRED)
INFL_SERIES = "CP0000EZ19M086NEST"   # euro-area HICP, all items, index, monthly (Eurostat via FRED)

REBALANCING = {
    "Annual rebalancing": "Y",
    "Quarterly rebalancing": "Q",
    "No rebalancing (fixed contribution weights)": None,
}
DEFAULT_RULE = "Annual rebalancing"

HERE = Path(__file__).parent
# One colour per series, wherever it appears
COLOUR = {"Your settings": "#257de0", "Prospectus strategy": "#f47230",
          "MSCI World (benchmark)": "#00b894", "Target": "#8a8a8a", "Cash (3-month rate)": "#8a8a8a"}


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
@st.cache_data(ttl=24 * 3600, show_spinner="Downloading prices from Yahoo Finance...")
def load_prices():
    """Adjusted daily closes in EUR. Live from Yahoo Finance; saved snapshot if that fails."""
    source = "Yahoo Finance (live download)"
    try:
        data = yf.download(TICKERS, start=DOWNLOAD_START, end=DOWNLOAD_END, interval="1d",
                           auto_adjust=True, progress=False, threads=False)
        prices = data["Close"].reindex(columns=TICKERS)
        prices.index = prices.index.tz_localize(None)
        complete = (len(prices) > 3500
                    and prices.loc[:START].notna().any().all()
                    and prices.index[-1] >= pd.Timestamp("2025-12-29"))
        if not complete:
            raise ValueError("incomplete download")
    except Exception:
        prices = pd.read_csv(HERE / "prices_snapshot.csv", index_col=0, parse_dates=True)[TICKERS]
        source = "saved snapshot of the Yahoo Finance data (live download was not available)"
    prices = prices.ffill(limit=3)          # isolated gaps filled with the previous close, as in the notebook
    return prices, source


@st.cache_data(ttl=24 * 3600, show_spinner="Downloading the risk-free rate from FRED...")
def load_rf_annual():
    """Annual risk-free rate by month (decimal). Live from FRED; saved snapshot if that fails."""
    source = "FRED (live download)"
    try:
        rf = pd.read_csv(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={RF_SERIES}",
                         index_col=0, parse_dates=True).iloc[:, 0] / 100
        if rf.loc[START:END].notna().sum() < 180:
            raise ValueError("incomplete download")
    except Exception:
        rf = pd.read_csv(HERE / "rf_snapshot.csv", index_col=0, parse_dates=True).iloc[:, 0] / 100
        source = "saved snapshot of the FRED data (live download was not available)"
    rf.index = rf.index.to_period("M")
    return rf, source


@st.cache_data(ttl=24 * 3600, show_spinner="Downloading consumer prices from FRED...")
def load_hicp():
    """Euro-area consumer price index by month. Live from FRED; saved snapshot if that fails."""
    source = "FRED (live download)"
    try:
        hicp = pd.read_csv(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={INFL_SERIES}",
                           index_col=0, parse_dates=True).iloc[:, 0]
        if hicp.loc["2010-12-01":END].notna().sum() < 181:
            raise ValueError("incomplete download")
    except Exception:
        hicp = pd.read_csv(HERE / "hicp_snapshot.csv", index_col=0, parse_dates=True).iloc[:, 0]
        source = "saved snapshot of the FRED data (live download was not available)"
    hicp.index = hicp.index.to_period("M")
    return hicp, source


def daily_inflation(hicp, index):
    """Each month's inflation spread evenly over that month's trading days (as in the notebook)."""
    monthly_inflation = hicp.pct_change()
    months = index.to_period("M")
    days_in_month = pd.Series(1, index=index).groupby(months).transform("sum")
    return pd.Series((1 + monthly_inflation.reindex(months).values) ** (1 / days_in_month.values) - 1,
                     index=index, name="Inflation")


# ----------------------------------------------------------------------------
# Calculations (same functions as the notebook)
# ----------------------------------------------------------------------------
def simulate(returns, weights, contribution_dates, rebalance_dates, contribution=CONTRIBUTION, tc=0.001):
    w = weights[returns.columns].values
    holdings = contribution * w * (1 - tc)      # first contribution, invested at the close before the sample starts
    port_ret, value, traded, weight_path = [], [], [], []

    for date, r in returns.iterrows():
        start_value = holdings.sum()
        holdings = holdings * (1 + r.values)    # today's market move
        flow, trade = 0.0, 0.0

        if date in contribution_dates:          # new money at the close, at the target weights
            holdings = holdings + contribution * w * (1 - tc)
            flow, trade = contribution, contribution

        if date in rebalance_dates:             # back to the target weights at the close
            total = holdings.sum()
            turnover = np.abs(total * w - holdings).sum()
            holdings = (total - tc * turnover) * w
            trade += turnover

        port_ret.append((holdings.sum() - flow) / start_value - 1)   # return excluding the new money
        value.append(holdings.sum())
        traded.append(trade)
        weight_path.append(holdings / holdings.sum())

    result = pd.DataFrame({"return": port_ret, "value": value, "traded": traded}, index=returns.index)
    weight_path = pd.DataFrame(weight_path, index=returns.index, columns=returns.columns)
    return result, weight_path


def performance(r, bench, rf):
    excess, excess_bench = r - rf, bench - rf
    beta, alpha = np.polyfit(excess_bench, excess, 1)       # slope, intercept
    active = r - bench
    tracking_error = active.std() * np.sqrt(PERIODS_PER_YEAR)
    wealth = (1 + r).cumprod()
    return pd.Series({
        "Average return (annualised, %)": r.mean() * PERIODS_PER_YEAR * 100,
        "Volatility (annualised, %)": r.std() * np.sqrt(PERIODS_PER_YEAR) * 100,
        "Sharpe ratio": excess.mean() / excess.std() * np.sqrt(PERIODS_PER_YEAR),
        "Alpha (% a year)": alpha * PERIODS_PER_YEAR * 100,
        "Beta": beta,
        "Tracking error (%)": tracking_error * 100,
        "Information ratio": active.mean() * PERIODS_PER_YEAR / tracking_error if tracking_error > 1e-12 else np.nan,
        "Maximum drawdown (%)": (wealth / wealth.cummax() - 1).min() * 100,
    })


def weights_for(equity_share_pct):
    """Scale the default mix: equities keep their 50:30 split, bonds and gold their 15:5 split."""
    if equity_share_pct == DEFAULT_EQUITY_SHARE:
        return DEFAULT_WEIGHTS.copy()
    e = equity_share_pct / 100
    w = DEFAULT_WEIGHTS.copy()
    w[EQUITY] = DEFAULT_WEIGHTS[EQUITY] / DEFAULT_WEIGHTS[EQUITY].sum() * e
    rest = [t for t in w.index if t not in EQUITY]
    w[rest] = DEFAULT_WEIGHTS[rest] / DEFAULT_WEIGHTS[rest].sum() * (1 - e)
    return w


@st.cache_data(show_spinner="Running the backtest...")
def run_backtest(returns, equity_share_pct, rule, cost_pct, with_contributions):
    weights = weights_for(equity_share_pct)
    days = returns.index.to_series()
    last_day = days.iloc[-1]                    # no trades on the very last day
    contribution_dates = set()
    if with_contributions:
        quarter_ends = days.groupby(days.index.to_period("Q")).max()
        contribution_dates = set(quarter_ends[quarter_ends < last_day])
    rebalance_dates = set()
    if REBALANCING[rule] is not None:
        rebal_ends = days.groupby(days.index.to_period(REBALANCING[rule])).max()
        rebalance_dates = set(rebal_ends[rebal_ends < last_day])

    result, weight_path = simulate(returns, weights, contribution_dates, rebalance_dates, tc=cost_pct / 100)
    invested = CONTRIBUTION * (1 + len(contribution_dates))
    traded = result["traded"].sum() + CONTRIBUTION          # + the initial purchase
    summary = {
        "weights": weights,
        "equity_path": weight_path[EQUITY].sum(axis=1),
        "cost_share": cost_pct / 100 * traded / invested * 100,
        "value_per_euro": result["value"].iloc[-1] / invested,
        "n_rebalances": len(rebalance_dates),
        "n_contributions": len(contribution_dates) + 1,
    }
    return result["return"], summary


# ----------------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Euro Growth Portfolio", page_icon="📈", layout="wide")
st.title("Euro Growth Portfolio: interactive backtest")
st.write(
    "A four-fund portfolio for a young euro-area investor, compared with the MSCI World index. "
    "Change the assumptions on the left to see how the results respond. "
    "The starting settings are the strategy described in our investor prospectus."
)

prices, price_source = load_prices()
rf_annual, rf_source = load_rf_annual()
hicp, hicp_source = load_hicp()

with st.sidebar:
    st.header("Assumptions")
    equity_share = st.slider(
        "Share in equities (%)", min_value=40, max_value=100, value=DEFAULT_EQUITY_SHARE, step=5, key="equity",
        help="Prospectus: 80%. Equities stay split 50:30 between the US and Europe; "
             "the rest stays split 15:5 between euro government bonds and gold.")
    rule = st.radio(
        "Rebalancing", list(REBALANCING), index=0, key="rule",
        help="Rebalancing sells what has grown above its target weight and buys what has fallen below, "
             "at the last trading day of the year or quarter. Without it, nothing is ever sold.")
    cost_pct = st.slider(
        "Trading cost (% of every euro traded)", min_value=0.0, max_value=0.50,
        value=DEFAULT_COST_PCT, step=0.05, format="%.2f", key="cost")
    with_contributions = st.toggle(
        "Invest every quarter", value=True, key="contrib",
        help="On: one contribution at the start and one at the end of every quarter. Off: a single lump sum at the start.")
    show_real = st.toggle(
        "Show growth after inflation", value=False, key="real",
        help="Restates the growth chart and the average return in real terms, using actual euro-area "
             "consumer price inflation (HICP) over the period.")
    first_year, last_year = st.select_slider(
        "Sample period", options=list(range(2011, 2026)), value=(2011, 2025), key="period",
        help="Prospectus: 2011 to 2025.")
    def _reset():
        for k in ("equity", "rule", "cost", "contrib", "period", "real"):
            st.session_state.pop(k, None)
    st.button("Reset to the prospectus settings", on_click=_reset)
    if last_year - first_year < 2:
        st.warning("Choose at least three years for meaningful statistics.")
        st.stop()

# Returns for the chosen sample
all_returns = prices.pct_change().loc[START:END]
sample = all_returns.loc[f"{first_year}-01-01":f"{last_year}-12-31"]
returns, bench_returns = sample[list(ASSETS)], sample[BENCHMARK]
rf = pd.Series(rf_annual.reindex(returns.index.to_period("M")).values,
               index=returns.index, name="Risk-free") / PERIODS_PER_YEAR
infl = daily_inflation(hicp, all_returns.index).reindex(returns.index)
if returns.isna().any().any() or bench_returns.isna().any() or rf.isna().any() or infl.isna().any():
    st.error("Some data are missing for this period. Please try again later.")
    st.stop()

is_default = (equity_share == DEFAULT_EQUITY_SHARE and rule == DEFAULT_RULE
              and abs(cost_pct - DEFAULT_COST_PCT) < 1e-9 and with_contributions)

your_ret, your = run_backtest(returns, equity_share, rule, cost_pct, with_contributions)
series = {"Your settings": your_ret}
if not is_default:
    default_ret, _ = run_backtest(returns, DEFAULT_EQUITY_SHARE, DEFAULT_RULE, DEFAULT_COST_PCT, True)
    series["Prospectus strategy"] = default_ret
else:
    series = {"Prospectus strategy": your_ret}
series["MSCI World (benchmark)"] = bench_returns
perf_returns = pd.DataFrame(series)
main = perf_returns.columns[0]
measures = pd.DataFrame({name: performance(perf_returns[name], bench_returns, rf) for name in perf_returns})

# Returns after inflation: (1 + return) / (1 + inflation) - 1, day by day
real_returns = (1 + perf_returns).div(1 + infl, axis=0) - 1
real_avg = real_returns.mean() * PERIODS_PER_YEAR * 100
real_cash = (1 + rf) / (1 + infl) - 1
price_rise = (1 + infl).prod() - 1

# Headline numbers
w = your["weights"]
st.subheader("Your portfolio" if not is_default else "The prospectus strategy")
st.caption(
    f"US equities {w['SXR8.DE']:.0%} · European equities {w['XSX6.DE']:.0%} · "
    f"Euro government bonds {w['XGLE.DE']:.0%} · Gold {w['4GLD.DE']:.0%} · "
    f"{rule.lower()} · trading cost {cost_pct:.2f}% · "
    f"{'quarterly contributions' if with_contributions else 'lump sum'} · {first_year} to {last_year}"
)
m = measures[main]
cols = st.columns(6)
if show_real:
    cols[0].metric("Real return a year", f"{real_avg[main]:.1f}%",
                   help=f"Average return after inflation. Before inflation: {m['Average return (annualised, %)']:.1f}% a year.")
else:
    cols[0].metric("Average return a year", f"{m['Average return (annualised, %)']:.1f}%")
cols[1].metric("Volatility a year", f"{m['Volatility (annualised, %)']:.1f}%")
cols[2].metric("Sharpe ratio", f"{m['Sharpe ratio']:.2f}")
cols[3].metric("Alpha a year", f"{m['Alpha (% a year)']:.2f}%")
cols[4].metric("Beta", f"{m['Beta']:.2f}")
cols[5].metric("Worst fall", f"{m['Maximum drawdown (%)']:.1f}%")

# Cumulative performance, all series starting at 1
st.subheader("Growth of 1 euro after inflation" if show_real else "Growth of 1 euro against the benchmark")
chart_returns = real_returns.copy() if show_real else perf_returns.copy()
if show_real:
    chart_returns["Cash (3-month rate)"] = real_cash
cum = (1 + chart_returns).cumprod()
start_day = prices.index[prices.index < perf_returns.index[0]][-1]      # last trading day before the sample
cum = pd.concat([pd.DataFrame(1.0, index=[start_day], columns=cum.columns), cum])
st.line_chart(cum, y=list(cum.columns), color=[COLOUR[c] for c in cum.columns],
              x_label="", y_label="Real value (start = 1)" if show_real else "Value (start = 1)", height=420)
caption = ("Time-weighted returns after trading costs. The lines show the growth of one euro invested at the start "
           "and exclude the new money added each quarter, so they are not an account balance. "
           "End values: " + " · ".join(f"{name} {cum[name].iloc[-1]:.2f}" for name in cum.columns) + ".")
if show_real:
    caption += (f" Values are in prices of the start of {first_year}: euro-area consumer prices rose "
                f"{price_rise:.1%} over the period, so a value above 1 means the investment bought more at the end "
                "than at the start. Cash is money held at the euro 3-month rate.")
st.caption(caption)

# Performance table
st.subheader("Performance measures")
table = measures.copy()
table.loc[["Alpha (% a year)", "Tracking error (%)", "Information ratio"], "MSCI World (benchmark)"] = np.nan
real_row = pd.DataFrame([real_avg], index=["Average return after inflation (annualised, %)"])
table = pd.concat([table.iloc[:1], real_row, table.iloc[1:]])
st.dataframe(table.style.format("{:.2f}", na_rep="–"), width="stretch")
st.caption(
    "Daily returns, annualised with 252 trading days. The Sharpe ratio and alpha use the euro-area 3-month "
    "interbank rate as the risk-free rate. Alpha and beta come from a regression of excess returns on the "
    "benchmark's excess returns; beta is not annualised. The information ratio is the average return difference "
    "to the benchmark divided by its volatility (the tracking error). The benchmark has no trading costs deducted. "
    "The return after inflation uses actual euro-area consumer prices (HICP); the other measures compare two "
    "returns with each other, so inflation leaves them practically unchanged."
)

# Drift and costs
left, right = st.columns([2, 1])
with left:
    st.subheader("Share of the portfolio in equities")
    eq = pd.DataFrame({main: your["equity_path"] * 100, "Target": float(equity_share)})
    st.line_chart(eq, y=list(eq.columns), color=[COLOUR[c] for c in eq.columns],
                  x_label="", y_label="% of portfolio", height=300)
with right:
    st.subheader("Costs and drift")
    st.metric("Trading costs, % of amount invested", f"{your['cost_share']:.2f}%")
    st.metric("Highest equity share", f"{your['equity_path'].max() * 100:.1f}%",
              help=f"Target: {equity_share}%")
    st.metric("Rebalancing trades", f"{your['n_rebalances']}")
    st.caption(f"{your['n_contributions']} contribution(s) of 1 euro. "
               f"Final value per euro invested: {your['value_per_euro']:.2f}.")

with st.expander("How the backtest works"):
    st.markdown(
        """
- **Instruments:** iShares Core S&P 500 (SXR8), Xtrackers STOXX Europe 600 (XSX6), Xtrackers II Eurozone
  Government Bond (XGLE) and Xetra-Gold (4GLD), all quoted in euros on Xetra. Benchmark: iShares Core MSCI World (EUNL).
- **Data:** daily closing prices adjusted for splits and distributions, from Yahoo Finance. Isolated missing
  prices are filled with the previous close.
- **Timing:** contributions and rebalancing trades take place at the close of the last trading day of the
  quarter or year, after that day's return is known. The new holdings earn returns from the next trading day,
  so no future information is used.
- **Costs:** the trading cost is charged on every euro bought or sold, including contributions.
- **Returns:** time-weighted, so the contributions themselves are excluded.
- **Inflation:** the euro-area Harmonised Index of Consumer Prices (HICP), all items, from Eurostat via FRED.
  Each month's inflation is spread evenly over that month's trading days, and the real return on a day is
  (1 + return) / (1 + inflation) − 1. This is actual past inflation, not a forecast.
- **Limits:** past performance over one period. Taxes and fund spreads are not modelled.
        """
    )

with st.expander("Check these results against the notebook"):
    st.write(
        "With the prospectus settings, this app uses the same functions and data as the group notebook. "
        "Download the daily returns below and pass them to `check_app(...)` in the notebook to compare every day."
    )
    st.download_button("Download daily returns (CSV)",
                       perf_returns[main].rename("return").to_csv().encode(),
                       file_name="app_daily_returns.csv", mime="text/csv")

st.divider()
st.caption(
    f"Prices: {price_source}. Risk-free rate: {rf_source}. Consumer prices: {hicp_source}. "
    "Educational project for 2270 Financial Modeling (Nova SBE); not investment advice."
)
