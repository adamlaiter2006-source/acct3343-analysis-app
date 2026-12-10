"""ACCT 3343 - Long Analysis App  ·  "Red Flag Radar"
SELL side: forensic accounting red flags  (STA, SNOA, Beneish PMAN, Altman Z)
BUY side : a different analysis - quality + value ranks (GPA, B/M)
Data     : universe.csv built in Colab with yfinance (latest two annual statements).
Rule     : missing values stay missing. A measure that cannot be computed never raises a flag or a rank.
"""
from statistics import NormalDist

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Red Flag Radar · ACCT 3343", page_icon="🛰️", layout="wide")

EXCLUDE = []  # tickers that may never appear as recommendations

# ---------------------------------------------------------------- look & feel
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=JetBrains+Mono:wght@400;600&display=swap');
.stApp {background: radial-gradient(1200px 600px at 10% -10%, #16223a 0%, #0b1020 55%, #070a14 100%); color:#e6e9f2;}
[data-testid="stSidebar"] {background:#0e1528; border-right:1px solid #1f2a44;}
h1, h2, h3, h4 {font-family:'Space Grotesk', sans-serif !important; letter-spacing:-0.01em;}
code, .mono {font-family:'JetBrains Mono', monospace !important;}
.hero {padding:18px 22px; border:1px solid #24314f; border-radius:16px;
       background:linear-gradient(135deg, rgba(255,77,94,.10), rgba(56,189,248,.08)); margin-bottom:10px;}
.hero h1 {margin:0; font-size:2.1rem;}
.hero p {margin:.25rem 0 0; color:#9fb0d0;}
.kpi {border:1px solid #24314f; border-radius:14px; padding:12px 16px; background:#0f172d;}
.kpi .v {font-family:'JetBrains Mono',monospace; font-size:1.9rem; font-weight:600;}
.kpi .l {color:#8a9bbd; font-size:.8rem; text-transform:uppercase; letter-spacing:.08em;}
.chip {display:inline-block; padding:2px 9px; border-radius:999px; font-size:.75rem; margin:2px 4px 2px 0;
       font-family:'JetBrains Mono',monospace; border:1px solid;}
.chip.red {color:#ff6b7a; border-color:#ff6b7a55; background:#ff4d5e14;}
.chip.ok  {color:#7dd3a0; border-color:#7dd3a055; background:#22c55e10;}
.chip.na  {color:#8a9bbd; border-color:#8a9bbd44;}
.why {border-left:3px solid #ff4d5e; padding:6px 12px; margin:6px 0; background:#ff4d5e0d; border-radius:0 8px 8px 0;}
.why.buy {border-left-color:#38bdf8; background:#38bdf80d;}
[data-testid="stHeader"] {background:transparent;}
[data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label, .stMarkdown, .stCaption, p, li, td, th {color:#d6ddee;}
[data-testid="stSidebar"] h2 {color:#e6e9f2;}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {color:#c9d3ea !important;}
[data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"] {color:#8a9bbd;}
[data-testid="stExpander"] details {background:#0f172d; border:1px solid #24314f; border-radius:12px;}
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary p {color:#e6e9f2 !important; background:#0f172d;}
button[data-baseweb="tab"] p {color:#9fb0d0; font-size:0.95rem;}
button[data-baseweb="tab"][aria-selected="true"] p {color:#ff6b7a;}
[data-testid="stCaptionContainer"] p {color:#8a9bbd !important;}
.stDownloadButton button {background:#0f172d; color:#e6e9f2; border:1px solid #24314f;}
</style>
""", unsafe_allow_html=True)

RED, BLUE, GREY = "#ff4d5e", "#38bdf8", "#3b4766"
PLOT = dict(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#c9d3ea", family="Space Grotesk, sans-serif"))


# ---------------------------------------------------------------- 1. data
@st.cache_data
def load():
    df = pd.read_csv("universe.csv").drop_duplicates("ticker").copy()
    # One row per company: drop extra share classes (GOOG/GOOGL, BRK-A/BRK-B), keep the larger one
    df = df.sort_values("market_cap_now", ascending=False)
    named = df["company_name"].notna() & (df["company_name"].astype(str).str.strip() != "")
    df = pd.concat([df[named].drop_duplicates("company_name"), df[~named]]).copy()
    df["sector"] = df["sector"].fillna("Unknown")
    df["industry"] = df["industry"].fillna("Unknown")
    return df


def ratio(a, b):
    """a / b with a zero denominator treated as missing (no division blow-ups)."""
    return a / b.replace(0, np.nan)


# ---------------------------------------------------------------- 2. course measures
@st.cache_data
def add_measures(df):
    d = df.copy()
    ta = d["total_assets"].where(d["total_assets"] > 0)
    ta_p = d["total_assets_prev"].where(d["total_assets_prev"] > 0)

    # Ch 2 · Gross profitability (Novy-Marx) and book-to-market
    d["GPA"] = d["gross_profit"] / ta
    me = d["market_equity"].where(d["market_equity"] > 0)
    d["BM"] = d["common_equity"].where(d["common_equity"] > 0) / me

    # Ch 3 · Simplified scaled total accruals
    d["STA"] = (d["net_income"] - d["operating_cash_flow"]) / ta

    # Ch 3 · Scaled net operating assets (course definitions; absent debt / MI / preferred = 0)
    op_assets = d["total_assets"] - d["cash"]
    op_liab = (d["total_assets"] - d["current_debt"].fillna(0) - d["long_term_debt"].fillna(0)
               - d["minority_interest"].fillna(0) - d["preferred_stock"].fillna(0) - d["common_equity"])
    d["SNOA"] = (op_assets - op_liab) / ta

    # Ch 3 · Beneish probability of manipulation (8-variable probit)
    s, sp = d["revenue"], d["revenue_prev"]
    d["DSRI"] = ratio(d["receivables"] / s, d["receivables_prev"] / sp)
    d["GMI"] = ratio(d["gross_profit_prev"] / sp, d["gross_profit"] / s)
    d["AQI"] = ratio(1 - (d["current_assets"] + d["net_ppe"]) / ta,
                     1 - (d["current_assets_prev"] + d["net_ppe_prev"]) / ta_p)
    d["SGI"] = ratio(s, sp)
    dep, dep_p = d["depreciation"].abs(), d["depreciation_prev"].abs()
    d["DEPI"] = ratio(dep_p / (dep_p + d["net_ppe_prev"]), dep / (dep + d["net_ppe"]))
    d["SGAI"] = ratio(d["sga"] / s, d["sga_prev"] / sp)
    d["TATA"] = d["STA"]
    d["LVGI"] = ratio((d["current_liabilities"] + d["long_term_debt"]) / ta,
                      (d["current_liabilities_prev"] + d["long_term_debt_prev"]) / ta_p)
    probit = (-4.84 + 0.920 * d["DSRI"] + 0.528 * d["GMI"] + 0.404 * d["AQI"] + 0.892 * d["SGI"]
              + 0.115 * d["DEPI"] - 0.172 * d["SGAI"] + 4.679 * d["TATA"] - 0.327 * d["LVGI"])
    nd = NormalDist()
    d["PMAN"] = probit.map(lambda z: nd.cdf(z) if pd.notna(z) else np.nan).astype(float)

    # Ch 4 · Altman Z  (0.012/0.014/0.033/0.006/0.999 with X1-X4 in % == 1.2/1.4/3.3/0.6/1.0 with ratios)
    wc = d["working_capital"].fillna(d["current_assets"] - d["current_liabilities"])
    tl = d["total_liabilities"].where(d["total_liabilities"] > 0)
    d["X1"], d["X2"], d["X3"] = wc / ta, d["retained_earnings"] / ta, d["ebit"] / ta
    d["X4"], d["X5"] = d["market_equity"] / tl, d["revenue"] / ta
    d["AltmanZ"] = 1.2 * d["X1"] + 1.4 * d["X2"] + 3.3 * d["X3"] + 0.6 * d["X4"] + 1.0 * d["X5"]
    d["mcap"] = d["market_cap_now"].fillna(d["market_equity"])

    # Currency guard: B/M and Altman X4 compare a USD share price with book values. For companies that
    # report in another currency (foreign ADRs: KRW, EUR, BRL, ...) that comparison is meaningless, so
    # those measures are set to missing. STA, SNOA, PMAN and GPA are unit-free ratios and stay valid.
    if "financial_currency" in d.columns:
        d["usd_reporter"] = d["financial_currency"].eq("USD")
        for m in ["BM", "AltmanZ", "X4"]:
            d[m] = d[m].where(d["usd_reporter"])
    else:
        d["usd_reporter"] = True
    return d


raw = add_measures(load())
MEASURES = {"STA": "Scaled total accruals", "SNOA": "Scaled net operating assets",
            "PMAN": "Beneish P(manipulation)", "AltmanZ": "Altman Z", "GPA": "Gross profitability",
            "BM": "Book-to-market"}

# ---------------------------------------------------------------- 3. presets + sidebar
PRESETS = {
    "Course default":   dict(sta=10, snoa=10, pman=10, z=1.81, n=2, gpa=70, bm=50),
    "Forensic Hawk 🦅": dict(sta=20, snoa=20, pman=20, z=1.81, n=1, gpa=80, bm=60),
    "Distress Hunter":  dict(sta=5,  snoa=5,  pman=5,  z=2.99, n=1, gpa=60, bm=40),
    "Deep Value":       dict(sta=10, snoa=10, pman=10, z=1.81, n=2, gpa=50, bm=80),
}
KEYS = {"sta": 10, "snoa": 10, "pman": 10, "z": 1.81, "n": 2, "gpa": 70, "bm": 50}
for k, v in KEYS.items():
    st.session_state.setdefault(k, v)


def apply_preset():
    for k, v in PRESETS[st.session_state["preset"]].items():
        st.session_state[k] = v


st.sidebar.markdown("## 🛰️ Red Flag Radar")
st.sidebar.selectbox("Strategy preset", list(PRESETS), key="preset", on_change=apply_preset,
                     help="One click re-tunes every slider below. You can still adjust any slider afterwards.")

with st.sidebar.expander("🌐 Universe", expanded=True):
    sectors = sorted(raw["sector"].unique())
    default_sectors = [s for s in sectors if s not in ("Financial Services", "Real Estate")]
    pick_sectors = st.multiselect("Sectors to include", sectors, default=default_sectors,
                                  help="Banks, insurers and REITs are off by default: accruals, NOA and "
                                       "Altman Z assume an industrial balance sheet.")
    min_cap = st.slider("Minimum market cap ($B)", 0.0, 50.0, 0.3, 0.1)

with st.sidebar.expander("🚩 SELL red flags", expanded=True):
    sta_pct = st.slider("STA · flag top x %", 1, 50, key="sta")
    snoa_pct = st.slider("SNOA · flag top x %", 1, 50, key="snoa")
    pman_pct = st.slider("PMAN · flag top x %", 1, 50, key="pman")
    z_cut = st.slider("Altman Z · flag below", 0.0, 4.0, step=0.01, key="z")
    n_req = st.slider("Red flags required for SELL", 1, 4, key="n")

with st.sidebar.expander("💎 BUY screen", expanded=True):
    gpa_min = st.slider("GPA · minimum percentile", 0, 95, step=5, key="gpa")
    bm_min = st.slider("B/M · minimum percentile", 0, 95, step=5, key="bm")
    w_gpa = st.slider("Weight on quality (GPA) vs value (B/M)", 0.0, 1.0, 0.5, 0.05)
    top_n = st.slider("Show top N BUY names", 5, 50, 20)


# ---------------------------------------------------------------- 4. screen engine
def screen(base, sta_pct, snoa_pct, pman_pct, z_cut, n_req, gpa_min, bm_min, w_gpa, top_n):
    u = base.copy()
    for m in ["STA", "SNOA", "PMAN", "GPA", "BM"]:
        u[m + "_pct"] = u[m].rank(pct=True) * 100       # NaN stays NaN
    u["flag_STA"] = u["STA_pct"] > 100 - sta_pct
    u["flag_SNOA"] = u["SNOA_pct"] > 100 - snoa_pct
    u["flag_PMAN"] = u["PMAN_pct"] > 100 - pman_pct
    u["flag_Z"] = u["AltmanZ"] < z_cut                   # NaN < x is False
    u["red_flags"] = u[FLAGS].sum(axis=1)
    u["SELL"] = u["red_flags"] >= n_req
    u["buy_score"] = w_gpa * u["GPA_pct"] + (1 - w_gpa) * u["BM_pct"]
    pool = u[(u["GPA_pct"] >= gpa_min) & (u["BM_pct"] >= bm_min) & (u["gross_profit"] > 0) & ~u["SELL"]]
    buy_t = pool.sort_values("buy_score", ascending=False).head(top_n)["ticker"]
    u["BUY"] = u["ticker"].isin(buy_t)
    u["Group"] = np.select([u["SELL"], u["BUY"]], ["SELL", "BUY"], "Neither")
    return u


FLAGS = ["flag_STA", "flag_SNOA", "flag_PMAN", "flag_Z"]
base = raw[raw["sector"].isin(pick_sectors) & (raw["mcap"] >= min_cap * 1e9) & ~raw["ticker"].isin(EXCLUDE)]
u = screen(base, sta_pct, snoa_pct, pman_pct, z_cut, n_req, gpa_min, bm_min, w_gpa, top_n)
sell = u[u["SELL"]].sort_values(["red_flags", "PMAN"], ascending=False)
buy = u[u["BUY"]].sort_values("buy_score", ascending=False)

# ---------------------------------------------------------------- 5. header
st.markdown(f"""
<div class="hero"><h1>🛰️ Red Flag Radar</h1>
<p>Forensic-accounting screen for overvalued stocks · SELL = earnings-quality &amp; distress red flags ·
BUY = quality + value · preset: <b>{st.session_state['preset']}</b></p></div>""", unsafe_allow_html=True)


def kpi(col, label, value, color="#e6e9f2"):
    col.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v" style="color:{color}">{value}</div></div>',
                 unsafe_allow_html=True)


k = st.columns(5)
kpi(k[0], "Companies screened", f"{len(u):,}")
kpi(k[1], "SELL candidates", len(sell), RED)
kpi(k[2], "BUY candidates", len(buy), BLUE)
kpi(k[3], "Avg flags · SELL list", f"{sell['red_flags'].mean():.1f}" if len(sell) else "–", RED)
kpi(k[4], "Median GPA · BUY list", f"{buy['GPA'].median():.2f}" if len(buy) else "–", BLUE)
st.write("")

tabs = st.tabs(["📋 Screener", "🔬 Forensic Lab", "🗺️ Sector Map", "🎛️ Sensitivity",
                "⚔️ Head-to-Head", "📝 Conclusions", "📚 Methodology & Data"])

fmt = {"STA": "{:.3f}", "SNOA": "{:.2f}", "PMAN": "{:.3f}", "AltmanZ": "{:.2f}", "GPA": "{:.3f}",
       "BM": "{:.2f}", "buy_score": "{:.1f}", "GPA_pct": "{:.0f}", "BM_pct": "{:.0f}", "mcap_b": "{:.1f}"}

# ---------------------------------------------------------------- tab 1 · screener
with tabs[0]:
    left, right = st.columns(2)
    with left:
        st.markdown("#### 🚩 SELL candidates")
        st.caption("Ranked by number of red flags, then manipulation probability.")
        t = sell.assign(mcap_b=sell["mcap"] / 1e9)[["ticker", "company_name", "sector", "red_flags", "STA", "SNOA",
                                                     "PMAN", "AltmanZ", "mcap_b"] + FLAGS]
        st.dataframe(t.style.format(fmt, na_rep="n/a").background_gradient(subset=["red_flags"], cmap="Reds"),
                     hide_index=True, width="stretch", height=420)
        st.download_button("⬇️ Download SELL list (CSV)", t.to_csv(index=False), "sell_candidates.csv")
    with right:
        st.markdown("#### 💎 BUY candidates")
        st.caption("Different analysis: quality + cheapness ranks; anything SELL-flagged is removed.")
        t = buy.assign(mcap_b=buy["mcap"] / 1e9)[["ticker", "company_name", "sector", "buy_score", "GPA",
                                                   "GPA_pct", "BM", "BM_pct", "mcap_b"]]
        st.dataframe(t.style.format(fmt, na_rep="n/a").background_gradient(subset=["buy_score"], cmap="Blues"),
                     hide_index=True, width="stretch", height=420)
        st.download_button("⬇️ Download BUY list (CSV)", t.to_csv(index=False), "buy_candidates.csv")

    st.markdown("#### 🔭 Explore the universe")
    c1, c2, c3, c4 = st.columns(4)
    opts = list(MEASURES)
    xm = c1.selectbox("X axis", opts, index=opts.index("STA"), format_func=lambda m: f"{m} · {MEASURES[m]}")
    ym = c2.selectbox("Y axis", opts, index=opts.index("GPA"), format_func=lambda m: f"{m} · {MEASURES[m]}")
    size_by_cap = c3.toggle("Bubble size = market cap", True)
    clip = c4.toggle("Trim extreme 1% outliers", True)
    p = u.dropna(subset=[xm, ym]).copy()
    if clip:
        for m in {xm, ym}:
            lo, hi = p[m].quantile([0.01, 0.99])
            p = p[p[m].between(lo, hi)]
    fig = px.scatter(p, x=xm, y=ym, color="Group", hover_name="ticker",
                     size=np.sqrt(p["mcap"].clip(lower=1)) if size_by_cap else None, size_max=28,
                     hover_data={"company_name": True, "red_flags": True, "sector": True},
                     color_discrete_map={"SELL": RED, "BUY": BLUE, "Neither": GREY},
                     category_orders={"Group": ["SELL", "BUY", "Neither"]})
    fig.update_layout(**PLOT, height=520, legend=dict(orientation="h", y=1.05))
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- tab 2 · forensic lab
BENEISH_FLAG = {"DSRI": 1.465, "GMI": 1.193, "AQI": 1.254, "SGI": 1.607, "DEPI": 1.077,
                "SGAI": 1.041, "LVGI": 1.111}   # Beneish (1999) average for manipulators


def why(row):
    out = []
    if row["flag_STA"]:
        out.append(f"<b>Accruals:</b> earnings exceed operating cash flow by {row['STA']:.1%} of assets "
                   f"(top {100 - row['STA_pct']:.0f}% of the universe). Profits are not turning into cash.")
    if row["flag_SNOA"]:
        out.append(f"<b>Bloated balance sheet:</b> net operating assets are {row['SNOA']:.0%} of total assets "
                   f"(top {100 - row['SNOA_pct']:.0f}%). Past accruals have piled up as operating assets.")
    if row["flag_PMAN"]:
        hot = [k for k, v in BENEISH_FLAG.items() if pd.notna(row[k]) and row[k] > v]
        out.append(f"<b>Manipulation risk:</b> Beneish PMAN = {row['PMAN']:.3f} (top {100 - row['PMAN_pct']:.0f}%)"
                   + (f"; indices above the manipulator average: {', '.join(hot)}." if hot else "."))
    if row["flag_Z"]:
        out.append(f"<b>Distress:</b> Altman Z = {row['AltmanZ']:.2f}, below the {z_cut:.2f} cutoff.")
    return out


with tabs[1]:
    names = u.sort_values("ticker")
    labels = names["ticker"] + " · " + names["company_name"].fillna("")
    default = labels[names["ticker"] == sell["ticker"].iloc[0]].index[0] if len(sell) else labels.index[0]
    choice = st.selectbox("🔍 Search any company", labels, index=list(labels.index).index(default))
    row = u[u["ticker"] == choice.split(" · ")[0]].iloc[0]
    status_color = {"SELL": RED, "BUY": BLUE}.get(row["Group"], "#8a9bbd")
    st.markdown(f"### {row['ticker']} · {row['company_name']}  "
                f"<span class='chip' style='color:{status_color};border-color:{status_color}'>{row['Group']}</span>",
                unsafe_allow_html=True)
    cur = row.get("financial_currency", "USD")
    st.caption(f"{row['sector']} · {row['industry']} · FY end {row['fiscal_period_end']} · "
               f"market cap ${row['mcap'] / 1e9:,.1f}B · reports in {cur if isinstance(cur, str) else 'n/a'}"
               + ("" if row["usd_reporter"] else " (B/M and Altman Z not computed: currency mismatch)"))

    chips = ""
    for f, name in zip(FLAGS, ["STA", "SNOA", "PMAN", "Altman Z"]):
        val = row[{"flag_STA": "STA", "flag_SNOA": "SNOA", "flag_PMAN": "PMAN", "flag_Z": "AltmanZ"}[f]]
        cls = "na" if pd.isna(val) else ("red" if row[f] else "ok")
        chips += f"<span class='chip {cls}'>{'🚩' if cls == 'red' else ('·' if cls == 'na' else '✓')} {name}</span>"
    st.markdown(chips, unsafe_allow_html=True)

    a, b = st.columns([1.1, 1])
    with a:
        st.markdown("**Profile vs. sector median** (percentile within the screened universe)")
        peers = u[u["sector"] == row["sector"]]
        axes = ["STA", "SNOA", "PMAN", "GPA", "BM"]
        mine = [row[m + "_pct"] for m in axes]
        med = [peers[m + "_pct"].median() for m in axes]
        z_pct = (u["AltmanZ"] <= row["AltmanZ"]).mean() * 100 if pd.notna(row["AltmanZ"]) else np.nan
        mine.append(100 - z_pct if pd.notna(z_pct) else np.nan)
        med.append(100 - (u["AltmanZ"] <= peers["AltmanZ"].median()).mean() * 100)
        cats = axes + ["Distress (inv. Z)"]
        rf = go.Figure()
        rf.add_trace(go.Scatterpolar(r=med + [med[0]], theta=cats + [cats[0]], name=f"{row['sector']} median",
                                     line=dict(color="#8a9bbd", dash="dot")))
        rf.add_trace(go.Scatterpolar(r=[np.nan_to_num(x) for x in mine] + [np.nan_to_num(mine[0])],
                                     theta=cats + [cats[0]], name=row["ticker"], fill="toself",
                                     line=dict(color=status_color)))
        rf.update_layout(**PLOT, height=420, polar=dict(radialaxis=dict(range=[0, 100], gridcolor="#24314f"),
                                                         angularaxis=dict(gridcolor="#24314f"), bgcolor="rgba(0,0,0,0)"))
        st.plotly_chart(rf, width="stretch")
    with b:
        st.markdown("**Beneish indices vs. the average manipulator**")
        comp = pd.DataFrame({"Index": list(BENEISH_FLAG), "Company": [row[k] for k in BENEISH_FLAG],
                             "Manipulator avg": list(BENEISH_FLAG.values())})
        bf = go.Figure()
        bf.add_bar(x=comp["Index"], y=comp["Company"],
                   marker_color=[RED if (pd.notna(c) and c > m) else BLUE for c, m in zip(comp["Company"], comp["Manipulator avg"])],
                   name=row["ticker"])
        bf.add_scatter(x=comp["Index"], y=comp["Manipulator avg"], mode="markers", name="Manipulator avg",
                       marker=dict(symbol="line-ew-open", size=26, color="#ffd166", line=dict(width=3)))
        bf.update_layout(**PLOT, height=300, legend=dict(orientation="h", y=1.15), yaxis_title="index")
        st.plotly_chart(bf, width="stretch")
        st.markdown(f"PMAN **{row['PMAN']:.3f}** · TATA **{row['TATA']:.3f}** · Altman Z **{row['AltmanZ']:.2f}**"
                    if pd.notna(row["PMAN"]) and pd.notna(row["AltmanZ"]) else "Some inputs are missing for this company: n/a values never raise a flag.")

    st.markdown("**🧾 Why the model says what it says**")
    reasons = why(row)
    if reasons:
        for r in reasons:
            st.markdown(f"<div class='why'>{r}</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='why buy'>No red flags at the current settings.</div>", unsafe_allow_html=True)
    if row["BUY"]:
        st.markdown(f"<div class='why buy'><b>BUY:</b> gross profitability in the {row['GPA_pct']:.0f}th percentile and "
                    f"book-to-market in the {row['BM_pct']:.0f}th percentile: a profitable business at a cheap price.</div>",
                    unsafe_allow_html=True)
    with st.expander("Altman Z build-up"):
        zt = pd.DataFrame({"Ratio": ["X1 WC/TA", "X2 RE/TA", "X3 EBIT/TA", "X4 MVE/TL", "X5 Sales/TA"],
                           "Value": [row["X1"], row["X2"], row["X3"], row["X4"], row["X5"]],
                           "Weight": [1.2, 1.4, 3.3, 0.6, 1.0]})
        zt["Contribution"] = zt["Value"] * zt["Weight"]
        st.dataframe(zt.round(3), hide_index=True, width="stretch")

# ---------------------------------------------------------------- tab 3 · sector map
with tabs[2]:
    g = u.groupby("sector").agg(companies=("ticker", "size"), SELL=("SELL", "sum"), BUY=("BUY", "sum"),
                                STA=("flag_STA", "mean"), SNOA=("flag_SNOA", "mean"),
                                PMAN=("flag_PMAN", "mean"), Z=("flag_Z", "mean")).reset_index()
    c1, c2 = st.columns([1.3, 1])
    with c1:
        st.markdown("**Where do the red flags cluster?** Share of each sector tripping each flag")
        hm = g.set_index("sector")[["STA", "SNOA", "PMAN", "Z"]] * 100
        hf = px.imshow(hm, text_auto=".0f", color_continuous_scale=["#0f172d", "#7a1f2b", RED], aspect="auto",
                       labels=dict(color="% flagged"))
        hf.update_layout(**PLOT, height=460)
        st.plotly_chart(hf, width="stretch")
    with c2:
        st.markdown("**SELL vs BUY names by sector**")
        long = g.melt(id_vars="sector", value_vars=["SELL", "BUY"], var_name="Side", value_name="n")
        bf = px.bar(long, y="sector", x="n", color="Side", orientation="h", barmode="group",
                    color_discrete_map={"SELL": RED, "BUY": BLUE})
        bf.update_layout(**PLOT, height=460, yaxis_title=None)
        st.plotly_chart(bf, width="stretch")
    tm = u[u["Group"] != "Neither"]
    if len(tm):
        st.markdown("**Candidate map** (box size = market cap)")
        tf = px.treemap(tm, path=["Group", "sector", "ticker"], values=tm["mcap"].clip(lower=1),
                        color="Group", color_discrete_map={"SELL": RED, "BUY": BLUE, "(?)": GREY})
        tf.update_layout(**PLOT, height=480, margin=dict(t=10, l=0, r=0, b=0))
        st.plotly_chart(tf, width="stretch")

# ---------------------------------------------------------------- tab 4 · sensitivity
with tabs[3]:
    st.markdown("**How robust is the SELL list?** Every cell re-runs the full screen with that combination; "
                "the other settings stay as in the sidebar.")
    pcts = [5, 10, 15, 20, 25, 30]
    grid = pd.DataFrame(index=[f"N ≥ {n}" for n in range(1, 5)], columns=[f"top {p}%" for p in pcts], dtype=float)
    for n in range(1, 5):
        for pc in pcts:
            r = screen(base, pc, pc, pc, z_cut, n, gpa_min, bm_min, w_gpa, top_n)
            grid.loc[f"N ≥ {n}", f"top {pc}%"] = r["SELL"].sum()
    sf = px.imshow(grid, text_auto=".0f", color_continuous_scale=["#0f172d", RED], aspect="auto",
                   labels=dict(x="Percentile cutoff used for STA, SNOA and PMAN", y="Red flags required", color="SELL names"))
    sf.update_layout(**PLOT, height=380)
    st.plotly_chart(sf, width="stretch")
    st.markdown("**Persistence:** names that stay SELL across every cell with N ≥ 2. These are the most robust calls.")
    sets = [set(screen(base, pc, pc, pc, z_cut, n, gpa_min, bm_min, w_gpa, top_n).query("SELL")["ticker"])
            for n in (2, 3) for pc in pcts]
    sets = [s for s in sets if s]
    core = set.intersection(*sets) if sets else set()
    st.write(", ".join(sorted(core)) if core else "No name survives every setting; loosen N or the cutoffs.")

# ---------------------------------------------------------------- tab 5 · head to head
with tabs[4]:
    pick = st.multiselect("Compare up to 4 companies", labels,
                          default=list(labels[names["ticker"].isin(list(sell["ticker"][:1]) + list(buy["ticker"][:1]))])[:2],
                          max_selections=4)
    if pick:
        cmp = u[u["ticker"].isin([p.split(" · ")[0] for p in pick])].set_index("ticker")
        show = cmp[["Group", "red_flags", "STA", "SNOA", "PMAN", "AltmanZ", "GPA", "BM", "buy_score"]].copy()
        for c in show.columns[1:]:
            show[c] = show[c].map(lambda x: "n/a" if pd.isna(x) else f"{x:.3f}".rstrip("0").rstrip("."))
        st.dataframe(show.T.astype(str), width="stretch")
        long = cmp[[m + "_pct" for m in ["STA", "SNOA", "PMAN", "GPA", "BM"]]].reset_index().melt(id_vars="ticker")
        long["variable"] = long["variable"].str.replace("_pct", "")
        hf = px.bar(long, x="variable", y="value", color="ticker", barmode="group",
                    labels=dict(value="percentile", variable=""))
        hf.update_layout(**PLOT, height=380)
        st.plotly_chart(hf, width="stretch")

# ---------------------------------------------------------------- tab 6 · conclusions
with tabs[5]:
    st.caption("Written for the course default settings (top 10% cutoffs, Altman Z < 1.81, at least 2 flags for SELL; "
               "GPA ≥ 70th and B/M ≥ 50th percentile for BUY). Moving the sliders changes the lists, not these cases.")

    def case(side, title, tags, body, verdict):
        color = RED if side == "SELL" else BLUE
        st.markdown(f"""<div style="border:1px solid #24314f;border-left:4px solid {color};border-radius:12px;
        padding:14px 18px;margin:10px 0;background:#0f172d">
        <div style="font-family:'Space Grotesk',sans-serif;font-size:1.25rem;font-weight:700">{title}</div>
        <div style="margin:4px 0 10px">{tags}</div>{body}
        <div style="margin-top:10px;padding:8px 12px;border-radius:8px;background:{color}1a"><b>Verdict:</b> {verdict}</div>
        </div>""", unsafe_allow_html=True)

    def chip(t, kind="red"):
        return f"<span class='chip {kind}'>{t}</span>"

    st.markdown("### 🚩 SELL cases")
    c1, c2 = st.columns(2)
    with c1:
        case("SELL", "TransDigm Group (TDG)",
             chip("🚩 STA top 10%") + chip("🚩 SNOA 0.81") + chip("🚩 Altman Z 1.66") + chip("PMAN 0.013", "ok"),
             """<p>TransDigm trips three of four red flags: accruals in the top decile, net operating assets equal to
             81% of total assets, and an Altman Z of 1.66, below the 1.81 distress cutoff. Its Beneish PMAN is low (0.013),
             so the screen is <b>not</b> pointing to manipulation. It is pointing to a balance sheet built from
             acquisitions and debt.</p>
             <p>TransDigm grows by buying aerospace parts makers and funds large special dividends with borrowing. That
             leaves goodwill-heavy operating assets (high SNOA) and heavy leverage (low Z). The business is very
             profitable, but the stock price assumes the debt-funded model keeps working. A downturn in air travel or
             higher refinancing costs would hit a company whose Z score is already in the distress zone.</p>""",
             "SELL candidate, on financial-risk grounds rather than an accounting-fraud concern. Next checks: the debt "
             "maturity schedule and the share of total assets that is goodwill.")
    with c2:
        case("SELL", "Ford Motor Company (F)",
             chip("🚩 PMAN 0.912") + chip("🚩 Altman Z 0.80") + chip("STA −0.102", "ok") + chip("SNOA 0.62", "ok"),
             """<p>Ford trips two red flags. Its manipulation probability is in the top decile of the screen, and its
             Altman Z is deep in the distress zone. Taken at face value, that combination says to avoid the stock.</p>
             <p>The two flags need to be read differently. Ford's low Z is partly a product of its business model: Ford
             Credit, its in-house lending arm, puts large amounts of debt on the consolidated balance sheet. That drags
             down X4 (market equity / liabilities) and X1 (working capital / assets). Altman built Z on manufacturers
             without captive finance arms, so it overstates Ford's distress. The PMAN flag is the more interesting one:
             the Forensic Lab's Beneish chart shows which indices push it up, and those are the ones to investigate.</p>""",
             "SELL candidate, medium conviction. The distress signal is overstated, but a high manipulation probability "
             "at a cyclical automaker is enough to stay away. Next check: whether the flagged Beneish indices are driven "
             "by Ford Credit's loan book rather than the auto business.")

    st.markdown("### 💎 BUY cases")
    c3, c4 = st.columns(2)
    with c3:
        case("BUY", "Universal Health Services (UHS)",
             chip("GPA 1.01 · p99", "ok") + chip("B/M 0.55 · p83", "ok") + chip("Altman Z 3.29", "ok") + chip("0 red flags", "ok"),
             """<p>UHS ranks in the 99th percentile for gross profitability and the 83rd percentile for book-to-market.
             It is a highly profitable business priced cheaply relative to its book value. It raises no SELL red flags,
             and its Altman Z of 3.29 is in the safe zone, so the low price is not a distress signal.</p>
             <p>One caveat: hospital operators report a thin cost-of-revenue line, which can inflate GPA, so
             profitability should be confirmed with operating margin. Even allowing for that, the market seems to be
             pricing UHS like a riskier company than its statements suggest.</p>""",
             "BUY candidate. Next check: operating margin and cash conversion over the last three to five years.")
    with c4:
        case("BUY", "Target Corporation (TGT)",
             chip("GPA 0.49 · p88", "ok") + chip("B/M 0.34 · p67", "ok") + chip("Altman Z 2.91", "ok") + chip("0 red flags", "ok"),
             """<p>Target passes both BUY screens. It turns a high share of its assets into gross profit for a big-box
             retailer, and its price is low relative to book value compared with the rest of the universe. Its Altman Z
             of 2.91 sits at the edge of the safe zone, so the cheap price is not a distress signal. Its accruals and SNOA
             are outside the red-flag range, so earnings appear to be backed by cash.</p>
             <p>The risk is the one every retailer faces: gross margin depends on pricing power and inventory
             management, and one bad year of markdowns can move GPA quickly. Retail is also mature and competitive, so
             some of the cheapness may be deserved.</p>""",
             "BUY candidate: a quality business at a value price, with clean earnings. Next check: its gross margin trend "
             "over three to five years against Walmart and Costco, to confirm this year's GPA is not a peak.")

    st.markdown("### 🧭 What the screen teaches")
    st.markdown("""
- **Flags need context.** TransDigm's and Ford's red flags come from capital structure (acquisition debt, a captive
  finance arm), not from evidence of manipulation. The Forensic Lab exists to tell those cases apart.
- **Cheap is not enough.** Both BUY names also clear the quality screen (GPA) and carry no accrual or distress flags.
  Cheapness without quality is often a value trap.
- **Model limits are part of the analysis.** Altman Z was built on manufacturers, and GPA can be inflated in service
  industries. The Sensitivity tab shows which SELL names survive every reasonable cutoff.
""")

# ---------------------------------------------------------------- tab 7 · methodology
with tabs[6]:
    st.markdown(r"""
**Universe.** The ~1,000 largest US-listed companies (NASDAQ + NYSE, market cap ≥ \$300M) from the Yahoo screener;
latest and prior annual statements. Financial Services and Real Estate are excluded by default because accruals,
net operating assets and Altman Z assume an industrial balance sheet.

**SELL: forensic red flags (Ch 3–4)**
| Measure | Formula | Flag |
|---|---|---|
| STA | (Net income − Operating cash flow) / Total assets | top x % |
| SNOA | (Operating assets − Operating liabilities) / Total assets; OA = TA − Cash; OL = TA − ST debt − LT debt − Minority interest − Preferred − Common equity | top x % |
| PMAN | Φ(−4.84 + 0.920 DSRI + 0.528 GMI + 0.404 AQI + 0.892 SGI + 0.115 DEPI − 0.172 SGAI + 4.679 TATA − 0.327 LVGI) | top x % |
| Altman Z | 1.2 X1 + 1.4 X2 + 3.3 X3 + 0.6 X4 + 1.0 X5 (= 0.012/0.014/0.033/0.006/0.999 form with X1–X4 in %) | below cutoff (1.81) |

A company is a SELL candidate when it trips at least **N** flags.

**BUY: a different analysis (Ch 2).** GPA = Gross profit / Total assets (quality); B/M = Book equity / Market equity
(value; market equity = shares × close at fiscal year end). Both must clear their minimum percentile; names are ranked
on a weighted average of the two percentiles. Any SELL-flagged company is removed.

**Missing data.** Nothing is filled with zero, except debt, minority interest and preferred stock that are absent from
the balance sheet (course rule for SNOA). A measure that cannot be computed shows as n/a and never raises a flag or a
BUY rank. Percentiles are computed only within the companies left after the universe filters, so every filter
changes the result.

**Currency guard.** About 13% of the universe are foreign companies (ADRs) that report in their home currency
(CAD, EUR, KRW, BRL, ...) while their share price is in USD. Book-to-market and Altman Z (X4 = market equity /
liabilities) would mix currencies for them, so those two measures are left missing for non-USD reporters. Their
accrual, SNOA and Beneish measures are unit-free ratios and are still used.
""")
    st.markdown("**Data coverage in the current universe**")
    cov = (u[list(MEASURES)].notna().mean() * 100).rename("% of companies with the measure").to_frame()
    cf = px.bar(cov.reset_index(), x="index", y="% of companies with the measure", text_auto=".0f",
                color_discrete_sequence=[BLUE])
    cf.update_layout(**PLOT, height=300, xaxis_title=None, yaxis_range=[0, 100])
    st.plotly_chart(cf, width="stretch")
    st.caption(f"Data: Yahoo Finance via yfinance · {len(raw):,} companies in universe.csv · built in Google Colab.")
