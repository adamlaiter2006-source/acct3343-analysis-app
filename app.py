"""ACCT 3343 - Long Analysis App
SELL side: accrual / manipulation / distress red flags (STA, SNOA, PMAN, Altman Z)
BUY side:  quality + value ranks (Gross profitability GPA, Book-to-market B/M)
Data: universe.csv built in Colab with yfinance (latest annual statements).
Missing values stay missing: a measure that cannot be computed never raises a flag.
"""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from statistics import NormalDist

st.set_page_config(page_title="ACCT 3343 Analysis App", layout="wide")

EXCLUDE = []  # tickers never allowed as recommendations


# ---------------------------------------------------------------- 1. Load data
@st.cache_data
def load():
    df = pd.read_csv("universe.csv")
    df = df.drop_duplicates("ticker").copy()
    df["sector"] = df["sector"].fillna("Unknown")
    return df


def safe_div(a, b):
    """Division that leaves a missing value when the denominator is missing, zero or negative."""
    b = b.where(b > 0)
    return a / b


def ratio(a, b):
    """Plain ratio (denominator may be negative, e.g. a margin); zero -> missing."""
    return a / b.replace(0, np.nan)


# ---------------------------------------------------------------- 2. Measures
@st.cache_data
def add_measures(df):
    d = df.copy()
    ta = d["total_assets"].where(d["total_assets"] > 0)

    # Ch 2 - Gross profitability and book-to-market
    d["GPA"] = d["gross_profit"] / ta
    me = d["market_equity"].where(d["market_equity"] > 0)
    d["BM"] = d["common_equity"].where(d["common_equity"] > 0) / me

    # Ch 3 - Simplified scaled total accruals
    d["STA"] = (d["net_income"] - d["operating_cash_flow"]) / ta

    # Ch 3 - Scaled net operating assets
    op_assets = d["total_assets"] - d["cash"]
    op_liab = (d["total_assets"] - d["current_debt"].fillna(0) - d["long_term_debt"].fillna(0)
               - d["minority_interest"].fillna(0) - d["preferred_stock"].fillna(0)
               - d["common_equity"])  # debt/MI/preferred absent on the statement = 0 (course rule)
    d["SNOA"] = (op_assets - op_liab) / ta

    # Ch 3 - Beneish probability of manipulation (8-variable probit, PMAN)
    s, sp = d["revenue"], d["revenue_prev"]
    ta_p = d["total_assets_prev"].where(d["total_assets_prev"] > 0)
    d["DSRI"] = ratio(d["receivables"] / s, d["receivables_prev"] / sp)
    d["GMI"] = ratio(d["gross_profit_prev"] / sp, d["gross_profit"] / s)
    d["AQI"] = ratio(1 - (d["current_assets"] + d["net_ppe"]) / ta,
                     1 - (d["current_assets_prev"] + d["net_ppe_prev"]) / ta_p)
    d["SGI"] = ratio(s, sp)
    dep, dep_p = d["depreciation"].abs(), d["depreciation_prev"].abs()
    d["DEPI"] = ratio(dep_p / (dep_p + d["net_ppe_prev"]), dep / (dep + d["net_ppe"]))
    d["SGAI"] = ratio(d["sga"] / s, d["sga_prev"] / sp)
    d["TATA"] = (d["net_income"] - d["operating_cash_flow"]) / ta
    d["LVGI"] = ratio((d["current_liabilities"] + d["long_term_debt"]) / ta,
                      (d["current_liabilities_prev"] + d["long_term_debt_prev"]) / ta_p)
    probit = (-4.84 + 0.920 * d["DSRI"] + 0.528 * d["GMI"] + 0.404 * d["AQI"]
              + 0.892 * d["SGI"] + 0.115 * d["DEPI"] - 0.172 * d["SGAI"]
              + 4.679 * d["TATA"] - 0.327 * d["LVGI"])
    nd = NormalDist()
    d["PMAN"] = probit.map(lambda z: nd.cdf(z) if pd.notna(z) else np.nan)

    # Ch 4 - Altman Z (X1-X4 as % with 0.012/0.014/0.033/0.006 = ratios with 1.2/1.4/3.3/0.6)
    wc = d["working_capital"].fillna(d["current_assets"] - d["current_liabilities"])
    tl = d["total_liabilities"].where(d["total_liabilities"] > 0)
    d["AltmanZ"] = (1.2 * wc / ta + 1.4 * d["retained_earnings"] / ta + 3.3 * d["ebit"] / ta
                    + 0.6 * d["market_equity"] / tl + 1.0 * d["revenue"] / ta)
    return d


raw = add_measures(load())

# ---------------------------------------------------------------- 3. Sidebar filters
st.sidebar.header("Universe filters")
sectors = sorted(raw["sector"].unique())
default_sectors = [s for s in sectors if s not in ("Financial Services", "Real Estate")]
pick_sectors = st.sidebar.multiselect("Sectors to include", sectors, default=default_sectors,
                                      help="Banks, insurers and REITs are excluded by default: "
                                           "accruals, NOA and Altman Z are not built for their balance sheets.")
min_cap = st.sidebar.slider("Minimum market cap ($ billions)", 0.0, 50.0, 0.3, 0.1)

st.sidebar.header("SELL red flags")
sta_pct = st.sidebar.slider("STA: flag the top x% (highest accruals)", 1, 50, 10)
snoa_pct = st.sidebar.slider("SNOA: flag the top x% (most bloated balance sheet)", 1, 50, 10)
pman_pct = st.sidebar.slider("PMAN: flag the top x% (highest manipulation probability)", 1, 50, 10)
z_cut = st.sidebar.slider("Altman Z: flag below", 0.0, 4.0, 1.81, 0.01)
n_req = st.sidebar.slider("Red flags required for SELL", 1, 4, 2)

st.sidebar.header("BUY screen")
gpa_min = st.sidebar.slider("GPA: minimum percentile", 0, 95, 70, 5)
bm_min = st.sidebar.slider("B/M: minimum percentile", 0, 95, 50, 5)
top_n = st.sidebar.slider("Show top N BUY names", 5, 50, 20)

# ---------------------------------------------------------------- 4. Screen
u = raw[raw["sector"].isin(pick_sectors)]
cap = u["market_cap_now"].fillna(u["market_equity"])
u = u[cap >= min_cap * 1e9].copy()
u = u[~u["ticker"].isin(EXCLUDE)]

# Percentiles are computed inside the screened universe, so every filter moves them.
for m in ["STA", "SNOA", "PMAN", "GPA", "BM"]:
    u[m + "_pct"] = u[m].rank(pct=True) * 100

u["flag_STA"] = u["STA_pct"] > 100 - sta_pct
u["flag_SNOA"] = u["SNOA_pct"] > 100 - snoa_pct
u["flag_PMAN"] = u["PMAN_pct"] > 100 - pman_pct
u["flag_Z"] = u["AltmanZ"] < z_cut           # NaN < x is False: missing never flags
flags = ["flag_STA", "flag_SNOA", "flag_PMAN", "flag_Z"]
u["red_flags"] = u[flags].sum(axis=1)
u["SELL"] = u["red_flags"] >= n_req

u["buy_score"] = u[["GPA_pct", "BM_pct"]].mean(axis=1, skipna=False)
buy_pool = u[(u["GPA_pct"] >= gpa_min) & (u["BM_pct"] >= bm_min) & (u["gross_profit"] > 0) & ~u["SELL"]]
buy = buy_pool.sort_values("buy_score", ascending=False).head(top_n)
u["BUY"] = u["ticker"].isin(buy["ticker"])
sell = u[u["SELL"]].sort_values(["red_flags", "STA"], ascending=False)

# ---------------------------------------------------------------- 5. Show
st.title("Overvalued-stock screener: SELL and BUY candidates")
st.caption("ACCT 3343 Financial Accounting Analysis · latest annual statements via yfinance")
c1, c2, c3 = st.columns(3)
c1.metric("Companies screened", len(u))
c2.metric("SELL candidates", len(sell))
c3.metric("BUY candidates", len(buy))

fmt = {"STA": "{:.3f}", "SNOA": "{:.2f}", "PMAN": "{:.3f}", "AltmanZ": "{:.2f}",
       "GPA": "{:.3f}", "BM": "{:.2f}", "buy_score": "{:.1f}", "GPA_pct": "{:.0f}", "BM_pct": "{:.0f}"}
left, right = st.columns(2)
with left:
    st.subheader("SELL candidates")
    st.caption("Earnings-quality and distress red flags. ✔ = flag raised.")
    show = sell[["ticker", "company_name", "sector", "red_flags", "STA", "SNOA", "PMAN", "AltmanZ"] + flags]
    st.dataframe(show.style.format(fmt, na_rep="n/a"), hide_index=True, width="stretch")
with right:
    st.subheader("BUY candidates")
    st.caption("Different analysis: quality (GPA) + cheapness (B/M); SELL-flagged names removed.")
    show = buy[["ticker", "company_name", "sector", "buy_score", "GPA", "GPA_pct", "BM", "BM_pct"]]
    st.dataframe(show.style.format(fmt, na_rep="n/a"), hide_index=True, width="stretch")

st.subheader("Quality vs. accruals")
u["Group"] = np.select([u["SELL"], u["BUY"]], ["SELL", "BUY"], "Neither")
plot = u.dropna(subset=["GPA", "STA"])
fig = px.scatter(plot, x="STA", y="GPA", color="Group", hover_name="ticker",
                 hover_data={"company_name": True, "red_flags": True, "BM": ":.2f"},
                 color_discrete_map={"SELL": "#c0392b", "BUY": "#1f6fb2", "Neither": "#c8c8c8"},
                 range_x=[plot["STA"].quantile(0.01), plot["STA"].quantile(0.99)],
                 range_y=[plot["GPA"].quantile(0.01), plot["GPA"].quantile(0.99)])
st.plotly_chart(fig, width="stretch")

st.subheader("Company drill-down")
choice = st.selectbox("Pick a company", u.sort_values("ticker")["ticker"] + " - " + u.sort_values("ticker")["company_name"].fillna(""))
row = u[u["ticker"] == choice.split(" - ")[0]].iloc[0]
a, b = st.columns(2)
with a:
    st.markdown("**SELL measures**")
    st.dataframe(pd.DataFrame({
        "Value": [row["STA"], row["SNOA"], row["PMAN"], row["AltmanZ"]],
        "Percentile": [row["STA_pct"], row["SNOA_pct"], row["PMAN_pct"], np.nan],
        "Flag": [row[f] for f in flags]}, index=["STA", "SNOA", "PMAN", "Altman Z"]).round(3))
    st.markdown("**Beneish components**")
    st.dataframe(row[["DSRI", "GMI", "AQI", "SGI", "DEPI", "SGAI", "TATA", "LVGI"]].astype(float).round(3).to_frame("Index"))
with b:
    st.markdown("**BUY measures**")
    st.dataframe(pd.DataFrame({"Value": [row["GPA"], row["BM"]],
                               "Percentile": [row["GPA_pct"], row["BM_pct"]]},
                              index=["GPA", "B/M"]).round(3))
    st.write(f"Sector: {row['sector']} · Industry: {row['industry']} · Fiscal year end: {row['fiscal_period_end']}")
    st.write(f"Status: **{row['Group']}** · red flags: {int(row['red_flags'])}")

st.subheader("Investment conclusions")
st.markdown("""
**SELL case** *(written by Adam)*

_To be written._

**BUY case** *(written by Adam)*

_To be written._
""")

with st.expander("Methodology and formulas"):
    st.markdown(r"""
**Universe.** ~1,000 largest US-listed companies (NASDAQ + NYSE, market cap ≥ \$300M) from the Yahoo
screener, latest annual statements. Financial Services and Real Estate are excluded by default because
accruals, net operating assets and Altman Z assume an industrial balance sheet.

**SELL – earnings quality and distress (Ch 3–4).** Each measure is a red flag:
- STA = (Net income − Operating cash flow) / Total assets — flag the top x%.
- SNOA = (Operating assets − Operating liabilities) / Total assets, where Operating assets = Total assets − Cash
  and Operating liabilities = Total assets − ST debt − LT debt − Minority interest − Preferred stock − Common equity — flag the top x%.
- PMAN = Φ(−4.84 + 0.920 DSRI + 0.528 GMI + 0.404 AQI + 0.892 SGI + 0.115 DEPI − 0.172 SGAI + 4.679 TATA − 0.327 LVGI) — flag the top x%.
- Altman Z = 1.2 X1 + 1.4 X2 + 3.3 X3 + 0.6 X4 + 1.0 X5 (X1 WC/TA, X2 RE/TA, X3 EBIT/TA, X4 MV equity/total liabilities,
  X5 Sales/TA) — equivalent to the 0.012/0.014/0.033/0.006/0.999 form with X1–X4 in percent; flag below the cutoff (1.81).
- A company is a SELL candidate when it has at least N red flags.

**BUY – quality and value (Ch 2), a different analysis.** GPA = Gross profit / Total assets; B/M = Book equity /
Market equity (shares × close at fiscal year end). Both are ranked as percentiles; companies must clear both
minimum percentiles and are ranked on the average. Any SELL-flagged company is removed.

**Missing data.** Nothing is filled with zero, except debt, minority interest and preferred stock that are absent
from the statement (course rule for SNOA). A measure that cannot be computed is shown as n/a and never raises a flag
or a BUY rank. Percentiles are computed only within the companies left after the filters.
""")
