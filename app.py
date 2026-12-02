"""Euro Growth Portfolio: interactive backtest.

Streamlit app for the 2270 Financial Modeling group assignment.
The calculations (simulate, performance) are the same as in the group notebook,
so the default settings reproduce the notebook's results.

Run locally with:  streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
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
# Names of the series, and one colour for each wherever it appears
YOURS, STRATEGY, BENCH, CASH = "Your settings", "Prospectus strategy", "MSCI World", "Cash at the 3-month rate"
INK, MUTED, RULE = "#12284c", "#5b6678", "#d5dbe5"
COLOUR = {STRATEGY: "#2a62b8", YOURS: "#2a9d8f", BENCH: "#b8860b", CASH: "#8d96a3"}
# The four holdings, in the blue-and-gold family of the prospectus
HOLDING_COLOUR = {"SXR8.DE": "#1b3a6b", "XSX6.DE": "#4f86d1", "XGLE.DE": "#a9c4e8", "4GLD.DE": "#c9a227"}
HOLDING_NAME = {"SXR8.DE": "US equities", "XSX6.DE": "European equities",
                "XGLE.DE": "Euro government bonds", "4GLD.DE": "Gold"}
CHART_FONT = '"Source Sans", "Source Sans 3", "Source Sans Pro", sans-serif'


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


@st.cache_data(show_spinner="Simulating 10,000 possible futures...")
def simulate_future(annual_mean, annual_vol, quarters=80, n_sim=10_000, seed=2270):
    """Monte Carlo as in the notebook: normal quarterly returns, 1 contributed at the start of each quarter.

    Returns the simulated wealth paths per 1 contributed each quarter (n_sim x quarters).
    """
    mu, sigma = annual_mean / 4, annual_vol / np.sqrt(4)
    r = np.random.RandomState(seed).normal(mu, sigma, (n_sim, quarters))   # same draws as the notebook's loop
    paths = np.zeros((n_sim, quarters))
    wealth = np.zeros(n_sim)
    for t in range(quarters):
        wealth = (wealth + 1.0) * (1 + r[:, t])
        paths[:, t] = wealth
    return paths


def euros(x):
    """Format an amount in euros, rounded to the nearest hundred (nearest ten below 10,000)."""
    x = float(x)
    text = f"€{abs(round(x, -2 if abs(x) >= 10_000 else -1)):,.0f}"
    return "-" + text if x < 0 and text != "€0" else text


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
    paid = pd.Series(0.0, index=returns.index)
    paid[list(contribution_dates)] = CONTRIBUTION
    summary = {
        "value_path": result["value"],                              # account value per 1 contributed each time
        "paid_path": CONTRIBUTION + paid.cumsum(),                  # money paid in so far
        "paid_flow": paid,                                          # contributions made on each day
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
st.set_page_config(page_title="Euro Growth Portfolio", layout="centered")

st.markdown(
    """
<style>
@import url("https://fonts.googleapis.com/css2?family=Spectral:wght@500;600;700&display=swap");
h1, h2, h3 {font-family: "Spectral", Georgia, serif !important;}
.block-container {max-width: 860px; padding-top: 2.6rem;}
.lede {font-size: 1.15rem; line-height: 1.55; color: inherit; max-width: 58ch; margin: 0 0 .35rem 0;}
.credit {color: inherit; opacity: .7; font-size: .9rem; margin: 0 0 1.7rem 0;}
.alloc {display: flex; gap: 2px; height: 46px; margin: .2rem 0 .55rem 0;}
.alloc div {display: flex; align-items: center; padding-left: 10px; color: #fff; font-weight: 600;
            font-variant-numeric: tabular-nums; min-width: 0; overflow: hidden; white-space: nowrap;}
.alloc div.light {color: #12284c;}
.alloc div:first-child {border-radius: 4px 0 0 4px;}
.alloc div:last-child {border-radius: 0 4px 4px 0;}
.alloc-key {display: flex; flex-wrap: wrap; gap: .3rem 1.4rem; font-size: .93rem; color: inherit; margin-bottom: 1.5rem;}
.alloc-key i {display: inline-block; width: 11px; height: 11px; border-radius: 2px; margin-right: .45rem;}
.alloc-key b {font-weight: 600; font-variant-numeric: tabular-nums;}
.verdict {font-family: "Spectral", Georgia, serif; font-weight: 500; font-size: 1.9rem; line-height: 1.28;
          color: inherit; max-width: 26ch; margin: .4rem 0 .8rem 0;}
.verdict-more {font-size: 1.05rem; line-height: 1.55; color: inherit; max-width: 62ch; margin: 0 0 1.2rem 0;}
table.score {width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; margin: .3rem 0 .5rem 0;}
table.score th, table.score td {padding: .5rem .2rem .5rem 1.6rem; border: 0; border-bottom: 1px solid rgba(128,128,128,.35); text-align: right;}
table.score th {font-weight: 600; color: inherit; border-bottom: 2px solid currentColor; vertical-align: bottom; white-space: nowrap;}
table.score th:first-child, table.score td:first-child {text-align: left; color: inherit; padding-left: .2rem;}
table.score td.note {color: inherit; opacity: .72; font-size: .88rem; text-align: left; padding-left: 1.6rem; width: 30%;}
.score-wrap {overflow-x: auto;}
@media (max-width: 1100px) {
  table.score td.note, table.score th.note {display: none;}
  table.score th {white-space: normal;}
}
table.score th i {display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: .4rem;}
.small {color: inherit; opacity: .72; font-size: .9rem; line-height: 1.5; max-width: 72ch; margin-bottom: 1.5rem;}
</style>
""",
    unsafe_allow_html=True,
)

prices, price_source = load_prices()
rf_annual, rf_source = load_rf_annual()
hicp, hicp_source = load_hicp()

# ---- Controls -----------------------------------------------------------------
with st.sidebar:
    st.subheader("Change an assumption")
    equity_share = st.slider(
        "Share in equities (%)", min_value=40, max_value=100, value=DEFAULT_EQUITY_SHARE, step=5, key="equity",
        help="The prospectus uses 80%. Equities stay split 50:30 between the US and Europe; "
             "the rest stays split 15:5 between euro government bonds and gold.")
    rule = st.radio(
        "Rebalancing", list(REBALANCING), index=0, key="rule",
        help="Rebalancing sells what has grown above its target weight and buys what has fallen below, "
             "on the last trading day of the year or quarter. Without it, nothing is ever sold.")
    cost_pct = st.slider(
        "Trading cost (% of every euro traded)", min_value=0.0, max_value=0.50,
        value=DEFAULT_COST_PCT, step=0.05, format="%.2f", key="cost")
    with_contributions = st.toggle(
        "Invest every quarter", value=True, key="contrib",
        help="On: 1 euro is invested at the start and another 1 euro at the end of each quarter. "
             "Off: 1 euro is invested once at the start and nothing is added.")
    saving = st.number_input(
        "Saved each quarter (€)" if with_contributions else "Invested once at the start (€)",
        min_value=50, max_value=5000, value=300, step=50, key="saving",
        help="Used to show results in euros. It does not change any percentage: doubling the amount doubles "
             "every euro figure.")
    show_real = st.toggle(
        "Show growth after inflation", value=False, key="real",
        help="Restates growth and the average return in real terms, using actual euro-area "
             "consumer price inflation (HICP) over the period.")
    first_year, last_year = st.select_slider(
        "Years tested", options=list(range(2011, 2026)), value=(2011, 2025), key="period",
        help="The prospectus uses 2011 to 2025.")

    def _reset():
        for k in ("equity", "rule", "cost", "contrib", "period", "real", "saving", "mc_haircut", "mc_inflation"):
            st.session_state.pop(k, None)
    st.button("Back to the prospectus settings", on_click=_reset)
    if last_year - first_year < 2:
        st.warning("Choose at least three years. Shorter periods say very little.")
        st.stop()

# ---- Calculations for the chosen settings -----------------------------------------
all_returns = prices.pct_change().loc[START:END]
sample = all_returns.loc[f"{first_year}-01-01":f"{last_year}-12-31"]
returns, bench_returns = sample[list(ASSETS)], sample[BENCHMARK]
rf = pd.Series(rf_annual.reindex(returns.index.to_period("M")).values,
               index=returns.index, name="Risk-free") / PERIODS_PER_YEAR
infl = daily_inflation(hicp, all_returns.index).reindex(returns.index)
if returns.isna().any().any() or bench_returns.isna().any() or rf.isna().any() or infl.isna().any():
    st.error("Some of the data for these years could not be loaded. Reload the page to try again.")
    st.stop()

is_default = (equity_share == DEFAULT_EQUITY_SHARE and rule == DEFAULT_RULE
              and abs(cost_pct - DEFAULT_COST_PCT) < 1e-9 and with_contributions)

your_ret, your = run_backtest(returns, equity_share, rule, cost_pct, with_contributions)
if is_default:
    series = {STRATEGY: your_ret}
else:
    default_ret, _ = run_backtest(returns, DEFAULT_EQUITY_SHARE, DEFAULT_RULE, DEFAULT_COST_PCT, True)
    series = {YOURS: your_ret, STRATEGY: default_ret}
series[BENCH] = bench_returns
perf_returns = pd.DataFrame(series)
main = perf_returns.columns[0]
measures = pd.DataFrame({name: performance(perf_returns[name], bench_returns, rf) for name in perf_returns})

# Returns after inflation: (1 + return) / (1 + inflation) - 1, day by day
real_returns = (1 + perf_returns).div(1 + infl, axis=0) - 1
real_avg = real_returns.mean() * PERIODS_PER_YEAR * 100
real_cash = (1 + rf) / (1 + infl) - 1
price_rise = (1 + infl).prod() - 1

chart_returns = real_returns.copy() if show_real else perf_returns.copy()
if show_real:
    chart_returns[CASH] = real_cash
cum = (1 + chart_returns).cumprod()
start_day = prices.index[prices.index < perf_returns.index[0]][-1]      # last trading day before the sample
cum = pd.concat([pd.DataFrame(1.0, index=[start_day], columns=cum.columns), cum])
end_value = cum.iloc[-1]
m, mb = measures[main], measures[BENCH]
w = your["weights"]


def base_layout(height, y_title, y_format=None, y_suffix=""):
    return dict(
        height=height, margin=dict(l=64, r=64, t=40, b=44), paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        font=dict(family=CHART_FONT, size=14, color="#1b2434"), hovermode="x unified",
        hoverlabel=dict(bgcolor="#ffffff", bordercolor=RULE, font=dict(family=CHART_FONT, size=13, color="#1b2434")),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, font=dict(size=13)),
        xaxis=dict(showgrid=False, linecolor=RULE, tickcolor=RULE, ticks="outside", tickfont=dict(color=MUTED),
                   hoverformat="%d %b %Y", automargin=True),
        yaxis=dict(title=dict(text=y_title, font=dict(color=MUTED, size=13), standoff=10), gridcolor="#e9edf3",
                   zeroline=False, tickfont=dict(color=MUTED), tickformat=y_format, ticksuffix=y_suffix,
                   automargin=True),
    )


PLOT_CONFIG = {"displayModeBar": False}

# ---- Header ----------------------------------------------------------------------
st.title("Euro Growth Portfolio")
st.markdown(
    '<div class="lede">Four funds, bought every quarter from a first salary and left to grow. '
    "This page tests that plan on the years 2011 to 2025 and lets you change it.</div>"
    '<div class="credit">Companion to the investor prospectus of Group J, 2270 Financial Modeling, Nova SBE. '
    "Designed for light mode: if the page looks dark, open the menu at the top right, choose Settings and "
    "pick the light theme.</div>",
    unsafe_allow_html=True,
)

# ---- The portfolio itself: one bar, split by weight -----------------------------------
segments, key = [], []
for t in ASSETS:
    share = float(w[t])
    if share <= 0:
        continue
    light = " class='light'" if t in ("XGLE.DE", "4GLD.DE") else ""
    label = f"{share:.0%}" if share >= 0.08 else ""
    segments.append(f"<div{light} style='flex:{share:.4f} 1 0; background:{HOLDING_COLOUR[t]}'>{label}</div>")
    key.append(f"<span><i style='background:{HOLDING_COLOUR[t]}'></i>{HOLDING_NAME[t]} <b>{share:.0%}</b></span>")
st.markdown(f"<div class='alloc' role='img' aria-label='Portfolio weights'>{''.join(segments)}</div>"
            f"<div class='alloc-key'>{''.join(key)}</div>", unsafe_allow_html=True)

tab_past, tab_savings, tab_future = st.tabs(
    ["What happened, 2011 to 2025", "Your savings in euros", "The next 20 years"])

with tab_past:
    # ---- What happened, in words -------------------------------------------------------
    subject = "This version of the portfolio" if not is_default else "The portfolio"
    after = " after inflation" if show_real else ""
    verdict = (f"One euro invested at the start of {first_year} was worth "
               f"{end_value[main]:.2f} by the end of {last_year}{after}.")
    gap = m["Maximum drawdown (%)"] - mb["Maximum drawdown (%)"]
    fall = (f"its worst fall was {abs(m['Maximum drawdown (%)']):.1f}%, against {abs(mb['Maximum drawdown (%)']):.1f}% for the index"
            if gap > 0.05 else
            f"its worst fall was {abs(m['Maximum drawdown (%)']):.1f}%, deeper than the index's {abs(mb['Maximum drawdown (%)']):.1f}%")
    more = (f"The MSCI World index reached {end_value[BENCH]:.2f}. "
            f"{subject} ended {'behind' if end_value[main] < end_value[BENCH] else 'ahead of'} it, and {fall}.")
    if not is_default:
        more += f" The prospectus strategy reached {end_value[STRATEGY]:.2f}."
    if show_real:
        more += (f" Prices rose {price_rise:.0%} over these years, and a euro kept in cash "
                 f"shrank to {end_value[CASH]:.2f}.")
    st.markdown(f"<div class='verdict'>{verdict}</div><div class='verdict-more'>{more}</div>", unsafe_allow_html=True)

    # ---- Growth chart -------------------------------------------------------------------
    fig = go.Figure()
    order = [c for c in (BENCH, STRATEGY, YOURS, CASH) if c in cum.columns]      # drawn back to front
    for name in order:
        fig.add_trace(go.Scatter(
            x=cum.index, y=cum[name], name=name, mode="lines",
            line=dict(color=COLOUR[name], width=2.6 if name == main else 1.8, dash="dot" if name == CASH else "solid"),
            hovertemplate="%{y:.2f}<extra>" + name + "</extra>"))
    # end labels, nudged apart when two lines finish close together
    ends = sorted(((float(end_value[n]), n) for n in order), reverse=True)
    span = float(cum.max().max() - min(cum.min().min(), 0.9)) or 1.0
    label_y, previous = {}, None
    for value, n in ends:
        y = value if previous is None else min(value, previous - 0.055 * span)
        label_y[n], previous = y, y
    for name in order:
        fig.add_annotation(x=cum.index[-1], y=label_y[name], text=f"{end_value[name]:.2f}", showarrow=False,
                           xanchor="left", xshift=8, font=dict(color=COLOUR[name], size=14, family=CHART_FONT))
    fig.add_hline(y=1, line_color="#9aa4b2", line_width=1)
    fig.update_layout(**base_layout(430, "Value of 1 euro" + (" in start-year prices" if show_real else "")))
    fig.update_layout(legend_traceorder="reversed")
    st.plotly_chart(fig, theme=None, config=PLOT_CONFIG, key="growth")
    st.markdown(
        "<div class='small'>Returns are time-weighted and after trading costs, so the lines follow one euro put in at the "
        "start. They leave out the new money added each quarter and are not an account balance."
        + (" Inflation is the euro-area consumer price index (HICP)." if show_real else "") + "</div>",
        unsafe_allow_html=True)

    # ---- Scorecard -----------------------------------------------------------------------
    st.subheader("Side by side with the index")
    rows = [
        ("Average return a year", "Average return (annualised, %)", "{:.1f}%", "Arithmetic average of daily returns, scaled to a year."),
        ("Average return a year, after inflation", None, "{:.1f}%", "The same, with euro-area inflation taken off."),
        ("Volatility a year", "Volatility (annualised, %)", "{:.1f}%", "How much returns swing. Lower is calmer."),
        ("Worst fall from a peak", "Maximum drawdown (%)", "{:.1f}%", "The deepest loss an investor would have sat through."),
        ("Sharpe ratio", "Sharpe ratio", "{:.2f}", "Return above cash for each unit of risk. Higher is better."),
        ("Beta", "Beta", "{:.2f}", "Move for each 1% move in the index."),
        ("Alpha a year", "Alpha (% a year)", "{:.2f}%", "Return beyond what beta alone explains."),
        ("Information ratio", "Information ratio", "{:.2f}", "Return gap to the index for each unit of deviation from it."),
    ]
    head = "".join(f"<th><i style='background:{COLOUR[c]}'></i>{c}</th>" for c in measures.columns)
    body = ""
    for label, row_key, fmt, note in rows:
        cells = ""
        for c in measures.columns:
            value = real_avg[c] if row_key is None else measures.loc[row_key, c]
            blank = c == BENCH and row_key in ("Alpha (% a year)", "Information ratio")
            cells += f"<td>{'–' if blank else fmt.format(value).replace('-', '−')}</td>"
        body += f"<tr><td>{label}</td>{cells}<td class='note'>{note}</td></tr>"
    st.markdown(f"<div class='score-wrap'><table class='score'><thead><tr><th></th>{head}<th class='note'></th></tr></thead>"
                f"<tbody>{body}</tbody></table></div>",
                unsafe_allow_html=True)

    # ---- Falls ---------------------------------------------------------------------------
    st.subheader("How deep the falls were")
    wealth = (1 + perf_returns[[main, BENCH]]).cumprod()
    drawdown = (wealth / wealth.cummax() - 1) * 100
    fig = go.Figure()
    for name in (BENCH, main):
        fig.add_trace(go.Scatter(x=drawdown.index, y=drawdown[name], name=name, mode="lines",
                                 line=dict(color=COLOUR[name], width=2.2 if name == main else 1.6),
                                 hovertemplate="%{y:.1f}%<extra>" + name + "</extra>"))
    fig.update_layout(**base_layout(300, "Below the previous peak", y_suffix="%"))
    fig.update_layout(legend_traceorder="reversed")
    st.plotly_chart(fig, theme=None, config=PLOT_CONFIG, key="falls")
    trough = drawdown[main].idxmin()
    st.markdown(
        f"<div class='small'>Each line shows how far the value stood below its earlier high. The lowest point for "
        f"{'this version' if not is_default else 'the portfolio'} was {trough:%d %B %Y}.</div>", unsafe_allow_html=True)

    # ---- Year by year ----------------------------------------------------------------------
    st.subheader("Year by year")
    yearly = ((1 + perf_returns[[main, BENCH]]).groupby(perf_returns.index.year).prod() - 1) * 100
    fig = go.Figure()
    for name in (main, BENCH):
        fig.add_trace(go.Bar(x=yearly.index.astype(str), y=yearly[name], name=name, marker_color=COLOUR[name],
                             marker_line_width=0, hovertemplate="%{y:.1f}%<extra>" + name + "</extra>"))
    fig.update_layout(**base_layout(300, "Return in the year", y_suffix="%"))
    fig.update_layout(barmode="group", bargap=0.28, bargroupgap=0.08, xaxis_type="category", hovermode="x")
    fig.add_hline(y=0, line_color="#9aa4b2", line_width=1)
    st.plotly_chart(fig, theme=None, config=PLOT_CONFIG, key="years")
    behind = int((yearly[main] < yearly[BENCH]).sum())
    losses = int((yearly[main] < 0).sum())
    st.markdown(
        f"<div class='small'>{'This version' if not is_default else 'The portfolio'} lost money in {losses} of "
        f"{len(yearly)} calendar years and trailed the index in {behind}.</div>", unsafe_allow_html=True)

    # ---- Does the mix stay put ---------------------------------------------------------------
    st.subheader("Does the mix stay put?")
    equity_path = your["equity_path"] * 100
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=equity_path.index, y=equity_path, name="Share in equities", mode="lines",
                             line=dict(color=COLOUR[main], width=2), hovertemplate="%{y:.1f}%<extra></extra>"))
    fig.add_hline(y=equity_share, line_color="#9aa4b2", line_width=1, line_dash="dash")
    fig.add_annotation(x=equity_path.index[-1], y=equity_share, text=f"target {equity_share}%", showarrow=False,
                       xanchor="left", xshift=8, bgcolor="#ffffff", font=dict(color=MUTED, size=13, family=CHART_FONT))
    fig.update_layout(**base_layout(270, "Share of the portfolio in equities", y_suffix="%"))
    fig.update_layout(showlegend=False, margin=dict(l=64, r=92, t=14, b=44))
    st.plotly_chart(fig, theme=None, config=PLOT_CONFIG, key="mix")
    if your["n_rebalances"]:
        mix = (f"The portfolio was brought back to its target {your['n_rebalances']} times. In between, the equity "
               f"share drifted as high as {equity_path.max():.1f}%.")
    else:
        mix = (f"Nothing was ever sold, so rising equity markets carried the equity share from {equity_share}% "
               f"to as much as {equity_path.max():.1f}%.")
    st.markdown(
        f"<div class='small'>{mix} Trading costs came to {your['cost_share']:.2f}% of the money invested, "
        f"across {your['n_contributions']} contribution{'s' if your['n_contributions'] != 1 else ''}.</div>",
        unsafe_allow_html=True)


# ---- The account in euros: what the chosen amount would have become --------------------------
with tab_savings:
    price_level = (1 + infl).cumprod()
    balance = your["value_path"] * saving
    paid_in_path = your["paid_path"] * saving
    if show_real:                                   # restate both in prices of the start of the sample
        balance = balance / price_level
        paid_in_path = saving + (your["paid_flow"] * saving / price_level).cumsum()
    how = (f"saved €{saving:,.0f} every quarter" if with_contributions else f"invested €{saving:,.0f} once")
    st.subheader(f"If you had {how}")
    gain = balance.iloc[-1] - paid_in_path.iloc[-1]
    st.markdown(
        f"<div class='verdict-more'>From the start of {first_year} to the end of {last_year} you would have paid in "
        f"{euros(paid_in_path.iloc[-1])} and ended with about {euros(balance.iloc[-1])}"
        f"{' in ' + str(first_year) + ' prices' if show_real else ''}, "
        f"{'a gain' if gain >= 0 else 'a loss'} of {euros(abs(gain))}.</div>", unsafe_allow_html=True)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=paid_in_path.index, y=paid_in_path, name="Money paid in", mode="lines",
                             line=dict(color=COLOUR[CASH], width=1.8, dash="dash", shape="hv"),
                             hovertemplate="€%{y:,.0f}<extra>Money paid in</extra>"))
    fig.add_trace(go.Scatter(x=balance.index, y=balance, name="Value of the account", mode="lines",
                             line=dict(color=COLOUR[main], width=2.4),
                             hovertemplate="€%{y:,.0f}<extra>Value of the account</extra>"))
    for value, colour in ((balance.iloc[-1], COLOUR[main]), (paid_in_path.iloc[-1], MUTED)):
        fig.add_annotation(x=balance.index[-1], y=float(value), text=euros(value), showarrow=False, xanchor="left",
                           xshift=8, font=dict(color=colour, size=14, family=CHART_FONT))
    fig.update_layout(**base_layout(320, "Euros" + (f" in {first_year} prices" if show_real else "")))
    fig.update_layout(margin=dict(l=64, r=92, t=40, b=44), legend_traceorder="reversed")
    fig.update_yaxes(tickprefix="€", tickformat=",.0f", rangemode="tozero")
    st.plotly_chart(fig, theme=None, config=PLOT_CONFIG, key="account")
    nominal_end, nominal_paid = float(your["value_path"].iloc[-1] * saving), float(your["paid_path"].iloc[-1] * saving)
    real_end = float(your["value_path"].iloc[-1] * saving / price_level.iloc[-1])
    real_paid = float(saving + (your["paid_flow"] * saving / price_level).sum())
    outcomes = [("Money paid in", nominal_paid, real_paid), ("Value at the end", nominal_end, real_end),
                ("Gain", nominal_end - nominal_paid, real_end - real_paid)]
    body = "".join(f"<tr><td>{label}</td><td>{euros(a_).replace('-', '−')}</td><td>{euros(b_).replace('-', '−')}</td></tr>"
                   for label, a_, b_ in outcomes)
    st.markdown(
        "<div class='score-wrap'><table class='score'><thead><tr><th></th><th>In euros of the day</th>"
        f"<th>In {first_year} prices</th></tr></thead><tbody>{body}</tbody></table></div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='small'>This is the account balance, so it includes every contribution and all trading costs. "
        "It rises with new money as well as with returns, which is why the first tab follows a single euro "
        "instead. The second column takes off euro-area inflation over the period.</div>", unsafe_allow_html=True)


# ---- The next 20 years: Monte Carlo ----------------------------------------------------------
with tab_future:
    base_mean = float(m["Average return (annualised, %)"])
    base_vol = float(m["Volatility (annualised, %)"])
    c2, c3 = st.columns(2)
    haircut = c2.slider(
        "Lower the average return by (points)", min_value=0.0, max_value=6.0, value=0.0, step=0.5, key="mc_haircut",
        help=f"0 keeps the average of the years tested, {base_mean:.1f}% a year. Those years were good ones for "
             "equities, so a lower figure is the cautious choice.")
    future_inflation = c3.slider(
        "Inflation (% a year)", min_value=0.0, max_value=5.0, value=2.0, step=0.5, key="mc_inflation",
        help="Used to restate future euros in today's money. 2% is the European Central Bank's target.")

    assumed_mean = base_mean - haircut
    paths = simulate_future(assumed_mean / 100, base_vol / 100)
    n_quarters = paths.shape[1]
    quarter_no = np.arange(1, n_quarters + 1)
    deflator = (1 + future_inflation / 100) ** (quarter_no / 4)                  # prices at the end of each quarter
    paid_in = saving * quarter_no
    paid_in_real = saving * np.cumsum(1 / (1 + future_inflation / 100) ** ((quarter_no - 1) / 4))
    pct = {p: np.percentile(paths, p, axis=0) * saving for p in (5, 25, 50, 75, 95)}
    pct_real = {p: v / deflator for p, v in pct.items()}
    final, final_real = paths[:, -1] * saving, paths[:, -1] * saving / deflator[-1]
    years_ahead = n_quarters // 4

    in_today = future_inflation > 0
    shown = pct_real if in_today else pct
    money = " in today's money" if in_today else ""
    st.markdown(
        f"<div class='verdict'>Saving €{saving:,.0f} a quarter for {years_ahead} years could become about "
        f"{euros(shown[50][-1])}{money}.</div>"
        f"<div class='verdict-more'>That is the middle of 10,000 simulated futures. You would pay in "
        f"{euros(paid_in[-1])} over the {years_ahead} years"
        + (f", worth {euros(paid_in_real[-1])} in today's money" if in_today else "") +
        f". In one future out of twenty the pot ends below "
        f"{euros(shown[5][-1])}, and in one out of twenty it ends above {euros(shown[95][-1])}. "
        f"The simulation assumes an average return of {assumed_mean:.1f}% a year with the volatility of "
        f"{'the portfolio' if is_default else 'the portfolio set on the left'}, {base_vol:.1f}%. "
        "The amount saved is set on the left.</div>",
        unsafe_allow_html=True)

    x = quarter_no / 4
    band = COLOUR[main]
    rgb = tuple(int(band[i:i + 2], 16) for i in (1, 3, 5))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=shown[95], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=shown[5], mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor=f"rgba({rgb[0]},{rgb[1]},{rgb[2]},0.14)", name="9 futures in 10", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=shown[75], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=shown[25], mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor=f"rgba({rgb[0]},{rgb[1]},{rgb[2]},0.26)", name="Half of all futures", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=shown[50], mode="lines", line=dict(color=band, width=2.6), name="Middle future",
                             hovertemplate="€%{y:,.0f}<extra>Middle future</extra>"))
    fig.add_trace(go.Scatter(x=x, y=shown[95], mode="lines", line=dict(width=0), showlegend=False,
                             hovertemplate="€%{y:,.0f}<extra>Lucky (1 in 20)</extra>"))
    fig.add_trace(go.Scatter(x=x, y=shown[5], mode="lines", line=dict(width=0), showlegend=False,
                             hovertemplate="€%{y:,.0f}<extra>Unlucky (1 in 20)</extra>"))
    paid_line = paid_in_real if in_today else paid_in
    fig.add_trace(go.Scatter(x=x, y=paid_line, mode="lines", line=dict(color=COLOUR[CASH], width=1.8, dash="dash"),
                             name="Money paid in", hovertemplate="€%{y:,.0f}<extra>Money paid in</extra>"))
    for value, colour in ((shown[95][-1], MUTED), (shown[50][-1], band), (shown[5][-1], MUTED)):
        fig.add_annotation(x=x[-1], y=value, text=euros(value), showarrow=False, xanchor="left", xshift=8,
                           font=dict(color=colour, size=14, family=CHART_FONT))
    fig.update_layout(**base_layout(430, "Value of the savings" + (" in today's money" if in_today else "")))
    fig.update_layout(margin=dict(l=64, r=92, t=40, b=44))
    fig.update_xaxes(title=dict(text="Years from now", font=dict(color=MUTED, size=13)), dtick=5, hoverformat=".2f")
    fig.update_yaxes(tickprefix="€", tickformat=",.0f")
    st.plotly_chart(fig, theme=None, config=PLOT_CONFIG, key="future")

    st.subheader(f"After {years_ahead} years")
    outcomes = [("Money paid in", paid_in[-1], paid_in_real[-1]),
                ("Unlucky future, 1 in 20", pct[5][-1], pct_real[5][-1]),
                ("Middle future", pct[50][-1], pct_real[50][-1]),
                ("Lucky future, 1 in 20", pct[95][-1], pct_real[95][-1])]
    body = "".join(f"<tr><td>{label}</td><td>{euros(a)}</td><td>{euros(b)}</td></tr>" for label, a, b in outcomes)
    st.markdown(
        "<div class='score-wrap'><table class='score'><thead><tr><th></th><th>In euros of that day</th>"
        f"<th>In today's money</th></tr></thead><tbody>{body}</tbody></table></div>", unsafe_allow_html=True)
    below = float(np.mean(final_real < paid_in_real[-1])) if in_today else float(np.mean(final < paid_in[-1]))
    chance = "fewer than 1 in 1,000" if below < 0.001 else f"about {below:.1%}"
    st.markdown(
        f"<div class='small'>Share of simulated futures that end with less than was paid in{money}: {chance}. "
        "This is an illustration, not a forecast. It assumes returns follow a normal distribution, that each "
        "quarter is independent of the last, and that the average never changes. Real markets crash harder and "
        "more often than that, so the unlucky cases here are probably too mild. Trading costs and taxes are "
        "left out.</div>", unsafe_allow_html=True)

# ---- Method and checks ------------------------------------------------------------------------
with st.expander("How this was calculated"):
    st.markdown(
        """
- **Funds:** iShares Core S&P 500 (SXR8), Xtrackers STOXX Europe 600 (XSX6), Xtrackers II Eurozone
  Government Bond (XGLE) and Xetra-Gold (4GLD), all quoted in euros on Xetra. The index is tracked with
  iShares Core MSCI World (EUNL).
- **Prices:** daily closes adjusted for splits and distributions, from Yahoo Finance. Isolated missing
  prices are filled with the previous close.
- **Timing:** contributions and rebalancing trades happen at the close of the last trading day of the
  quarter or year, after that day's return is known. New holdings earn returns from the next trading day,
  so no future information is used.
- **Costs:** charged on every euro bought or sold, including contributions. The index has no costs deducted.
- **Measures:** daily returns, annualised with 252 trading days. The Sharpe ratio and alpha use the euro-area
  3-month interbank rate as the risk-free rate. Alpha and beta come from a regression of excess returns on the
  index's excess returns.
- **Inflation:** the euro-area Harmonised Index of Consumer Prices (HICP) from Eurostat via FRED. Each month's
  inflation is spread evenly over that month's trading days. This is past inflation, not a forecast.
- **The next 20 years:** 10,000 simulated paths of 80 quarterly returns drawn from a normal distribution, with one
  contribution at the start of each quarter, as in the notebook. The quarterly average is the annual average
  divided by 4, and the quarterly volatility is the annual volatility divided by 2. Future values are restated
  in today's money with the inflation rate chosen on that tab.
- **What is left out:** taxes and fund spreads. The backtest describes one period and does not predict the next.
        """
    )

with st.expander("Check the numbers against the notebook"):
    st.markdown(
        "With the prospectus settings, this page uses the same functions and data as the group notebook. "
        "The table gives every measure to four decimals. To compare day by day, download the returns and pass "
        "them to `check_app(...)` in the notebook. For the 20-year simulation, the notebook's figures are per 1 "
        "contributed each quarter and before inflation: with no lowering of returns they are a median of 264, "
        "a 5th percentile of 143 and a 95th percentile of 497.")
    table = measures.copy()
    table.loc[["Alpha (% a year)", "Tracking error (%)", "Information ratio"], BENCH] = np.nan
    real_row = pd.DataFrame([real_avg], index=["Average return after inflation (annualised, %)"])
    table = pd.concat([table.iloc[:1], real_row, table.iloc[1:]])
    st.dataframe(table.style.format("{:.4f}", na_rep="–"), width="stretch")
    st.download_button("Download daily returns (CSV)",
                       perf_returns[main].rename("return").to_csv().encode(),
                       file_name="app_daily_returns.csv", mime="text/csv")

st.markdown(
    f"<div class='small' style='margin-top:2rem'>Prices: {price_source}. Risk-free rate: {rf_source}. "
    f"Consumer prices: {hicp_source}. A student project, not investment advice.</div>", unsafe_allow_html=True)
