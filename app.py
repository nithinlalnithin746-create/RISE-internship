import streamlit as st
import pandas as pd
import numpy as np
from prophet import Prophet
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy import stats
import warnings
import io
import zipfile

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="ForecastIQ · Sales Intelligence",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

  html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

  [data-testid="stSidebar"] { background: #0d0d0d; border-right: 1px solid #1f1f1f; }
  [data-testid="stSidebar"] * { color: #e0e0e0 !important; }
  [data-testid="stSidebar"] .stSlider > label,
  [data-testid="stSidebar"] .stSelectbox > label,
  [data-testid="stSidebar"] .stMultiSelect > label,
  [data-testid="stSidebar"] .stCheckbox > label {
    color: #a0a0a0 !important; font-size: 0.78rem;
    letter-spacing: 0.08em; text-transform: uppercase;
  }

  .main .block-container { padding: 2rem 2.5rem 4rem; max-width: 1400px; }

  .hero-header {
    background: linear-gradient(135deg, #0d0d0d 0%, #141414 50%, #0d1117 100%);
    border: 1px solid #1f2937; border-radius: 16px;
    padding: 2.5rem 3rem; margin-bottom: 2rem;
    position: relative; overflow: hidden;
  }
  .hero-header::before {
    content: ''; position: absolute; top: -60px; right: -60px;
    width: 240px; height: 240px;
    background: radial-gradient(circle, rgba(99,102,241,0.15) 0%, transparent 70%);
    border-radius: 50%;
  }
  .hero-title { font-family: 'Syne', sans-serif; font-size: 2.4rem; font-weight: 800; color: #f9fafb; letter-spacing: -0.02em; margin: 0; }
  .hero-subtitle { font-size: 0.95rem; color: #6b7280; margin-top: 0.4rem; font-weight: 300; }
  .hero-badge {
    display: inline-block; background: rgba(99,102,241,0.15);
    border: 1px solid rgba(99,102,241,0.3); color: #818cf8;
    font-family: 'DM Mono', monospace; font-size: 0.7rem;
    padding: 3px 10px; border-radius: 99px;
    letter-spacing: 0.1em; text-transform: uppercase; margin-bottom: 1rem;
  }

  .kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; margin-bottom: 2rem; }
  .kpi-card { background: #111111; border: 1px solid #1f1f1f; border-radius: 12px; padding: 1.25rem 1.5rem; position: relative; overflow: hidden; }
  .kpi-card::after { content: ''; position: absolute; bottom: 0; left: 0; right: 0; height: 2px; }
  .kpi-card.indigo::after { background: linear-gradient(90deg, #6366f1, #818cf8); }
  .kpi-card.emerald::after { background: linear-gradient(90deg, #10b981, #34d399); }
  .kpi-card.amber::after { background: linear-gradient(90deg, #f59e0b, #fcd34d); }
  .kpi-card.rose::after { background: linear-gradient(90deg, #f43f5e, #fb7185); }
  .kpi-label { font-size: 0.72rem; color: #6b7280; letter-spacing: 0.1em; text-transform: uppercase; margin-bottom: 0.5rem; font-family: 'DM Mono', monospace; }
  .kpi-value { font-family: 'Syne', sans-serif; font-size: 1.8rem; font-weight: 700; color: #f9fafb; }
  .kpi-delta { font-size: 0.78rem; margin-top: 0.3rem; }
  .kpi-delta.up { color: #10b981; }
  .kpi-delta.down { color: #f43f5e; }
  .kpi-delta.neutral { color: #6b7280; }

  .section-header {
    display: flex; align-items: center; gap: 10px;
    font-family: 'Syne', sans-serif; font-size: 1.1rem; font-weight: 700; color: #f9fafb;
    margin: 2rem 0 1rem; padding-bottom: 0.6rem; border-bottom: 1px solid #1f1f1f;
  }
  .section-dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }

  .metric-chip {
    display: inline-flex; align-items: center; gap: 6px;
    background: #111; border: 1px solid #1f1f1f; border-radius: 8px;
    padding: 6px 12px; font-family: 'DM Mono', monospace;
    font-size: 0.78rem; color: #a0a0a0; margin: 4px;
  }
  .metric-chip span { color: #f9fafb; font-weight: 500; }

  .stTabs [data-baseweb="tab-list"] { background: #111; border-radius: 10px; padding: 4px; gap: 4px; border: 1px solid #1f1f1f; }
  .stTabs [data-baseweb="tab"] { border-radius: 7px; font-size: 0.82rem; font-family: 'DM Mono', monospace; letter-spacing: 0.05em; color: #6b7280; background: transparent; }
  .stTabs [aria-selected="true"] { background: #1f1f1f !important; color: #f9fafb !important; }
  .stTabs [data-baseweb="tab-panel"] { padding-top: 1.5rem; }

  hr { border-color: #1f1f1f; }

  .info-box { background: rgba(99,102,241,0.07); border: 1px solid rgba(99,102,241,0.2); border-radius: 10px; padding: 1rem 1.25rem; font-size: 0.85rem; color: #a5b4fc; margin-bottom: 1rem; }
  .warn-box { background: rgba(245,158,11,0.07); border: 1px solid rgba(245,158,11,0.2); border-radius: 10px; padding: 1rem 1.25rem; font-size: 0.85rem; color: #fcd34d; margin-bottom: 1rem; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# HERO
# ─────────────────────────────────────────────
st.markdown("""
<div class="hero-header">
  <div class="hero-badge">2019–2020 · European Sales Export</div>
  <div class="hero-title">ForecastIQ</div>
  <div class="hero-subtitle">Industrial-grade sales intelligence &amp; time-series forecasting — powered by Meta Prophet</div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
PLOTLY_DARK = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(13,13,13,1)",
    font=dict(family="DM Sans, sans-serif", color="#9ca3af"),
    xaxis=dict(gridcolor="#1f2937", zeroline=False, showgrid=True),
    yaxis=dict(gridcolor="#1f2937", zeroline=False, showgrid=True),
    margin=dict(l=20, r=20, t=40, b=20),
)

COLORS = ["#6366f1","#10b981","#f59e0b","#f43f5e","#a78bfa","#34d399",
          "#fb923c","#38bdf8","#e879f9","#84cc16"]

def fmt_eur(n):
    if abs(n) >= 1e6: return f"€{n/1e6:.2f}M"
    if abs(n) >= 1e3: return f"€{n/1e3:.1f}K"
    return f"€{n:.2f}"

def fmt_num(n):
    if abs(n) >= 1e6: return f"{n/1e6:.2f}M"
    if abs(n) >= 1e3: return f"{n/1e3:.1f}K"
    return f"{n:.1f}"

def detect_anomalies(df, threshold):
    df = df.copy()
    df["z_score"] = np.nan
    df["anomaly"] = False
    valid = df["y"].notna()
    if valid.sum() > 1:
        z = np.abs(stats.zscore(df.loc[valid, "y"]))
        df.loc[valid, "z_score"] = z
        df.loc[valid, "anomaly"] = z > threshold
    return df

# ─────────────────────────────────────────────
# LOAD & CLEAN DATA
# ─────────────────────────────────────────────
@st.cache_data
def load_data(file):
    df = pd.read_csv(file)
    df.columns = df.columns.str.strip()
    # Clean order_value_EUR: remove commas, cast to float
    df["order_value_EUR"] = (
        df["order_value_EUR"].astype(str).str.replace(",", "", regex=False).astype(float)
    )
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["profit"] = df["order_value_EUR"] - df["cost"]
    df["margin_pct"] = (df["profit"] / df["order_value_EUR"] * 100).round(2)
    df.dropna(subset=["date", "order_value_EUR"], inplace=True)
    df.sort_values("date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

# File uploader
uploaded_file = st.file_uploader(
    "📂 Upload your Sales Export CSV",
    type=["csv"],
    help="Upload Sales-Export_2019-2020.csv or any file with the same columns: country, order_value_EUR, cost, date, category, customer_name, sales_manager, sales_rep, device_type, order_id"
)

if uploaded_file is None:
    st.markdown("""
    <div style="text-align:center;padding:4rem 2rem;color:#4b5563;">
      <div style="font-size:3rem;margin-bottom:1rem;">📂</div>
      <div style="font-family:'Syne',sans-serif;font-size:1.2rem;color:#9ca3af;font-weight:600;">Upload your CSV to get started</div>
      <div style="font-size:0.9rem;margin-top:0.5rem;color:#6b7280;">Expected columns: <code style="color:#818cf8">country, order_value_EUR, cost, date, category, customer_name, sales_manager, sales_rep, device_type, order_id</code></div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

try:
    raw_df = load_data(uploaded_file)
except Exception as e:
    st.error(f"Failed to load file: {e}")
    st.stop()

# ─────────────────────────────────────────────
# SIDEBAR — Filters + Model Config
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🔍 Data Filters")
    st.divider()

    all_countries  = sorted(raw_df["country"].unique())
    all_categories = sorted(raw_df["category"].unique())
    all_devices    = sorted(raw_df["device_type"].unique())

    sel_countries  = st.multiselect("Countries",   all_countries,  default=all_countries)
    sel_categories = st.multiselect("Categories",  all_categories, default=all_categories)
    sel_devices    = st.multiselect("Device Types", all_devices,   default=all_devices)

    st.divider()
    st.markdown("### ⚙️ Forecast Settings")

    periods    = st.slider("Days to forecast", 7, 365, 90)
    agg_metric = st.selectbox("Forecast metric", ["Revenue (EUR)", "Profit (EUR)", "Order Count"])

    yearly_seasonality      = st.checkbox("Yearly seasonality",  value=True)
    weekly_seasonality      = st.checkbox("Weekly seasonality",  value=True)
    interval_width          = st.slider("Confidence interval", 0.5, 0.99, 0.80, step=0.01)
    changepoint_prior_scale = st.slider("Changepoint flexibility", 0.001, 0.5, 0.05, step=0.001, format="%.3f")
    seasonality_prior_scale = st.slider("Seasonality strength",    0.01, 20.0, 10.0, step=0.1)
    anomaly_threshold       = st.slider("Anomaly z-score threshold", 1.5, 4.0, 2.5, step=0.1)

    run_cv     = st.checkbox("Run cross-validation", value=False)
    cv_horizon = "30 days"
    if run_cv:
        cv_horizon = st.text_input("CV horizon (e.g. 30 days)", "30 days")

    st.divider()
    st.caption("ForecastIQ uses Meta's Prophet for Bayesian time-series forecasting with changepoint detection.")

# ─────────────────────────────────────────────
# APPLY FILTERS
# ─────────────────────────────────────────────
df = raw_df[
    raw_df["country"].isin(sel_countries) &
    raw_df["category"].isin(sel_categories) &
    raw_df["device_type"].isin(sel_devices)
].copy()

if df.empty:
    st.markdown('<div class="warn-box">⚠ No data matches your filter selection. Please widen the filters.</div>', unsafe_allow_html=True)
    st.stop()

# ─────────────────────────────────────────────
# AGGREGATE DAILY FOR PROPHET
# ─────────────────────────────────────────────
if agg_metric == "Revenue (EUR)":
    daily = df.groupby("date")["order_value_EUR"].sum().reset_index()
    daily.columns = ["ds", "y"]
    y_label = "Revenue (EUR)"
elif agg_metric == "Profit (EUR)":
    daily = df.groupby("date")["profit"].sum().reset_index()
    daily.columns = ["ds", "y"]
    y_label = "Profit (EUR)"
else:
    daily = df.groupby("date").size().reset_index(name="y")
    daily.rename(columns={"date": "ds"}, inplace=True)
    y_label = "Order Count"

daily.sort_values("ds", inplace=True)
daily.reset_index(drop=True, inplace=True)

# ─────────────────────────────────────────────
# KPI CARDS
# ─────────────────────────────────────────────
total_rev    = df["order_value_EUR"].sum()
total_profit = df["profit"].sum()
avg_margin   = df["margin_pct"].mean()
total_orders = len(df)

half   = len(daily) // 2
prior  = daily["y"].iloc[:half].sum()
recent = daily["y"].iloc[half:].sum()
delta  = ((recent - prior) / prior * 100) if prior != 0 else 0
delta_cls = "up" if delta >= 0 else "down"
delta_sym = "▲" if delta >= 0 else "▼"

top_country  = df.groupby("country")["order_value_EUR"].sum().idxmax()
top_category = df.groupby("category")["order_value_EUR"].sum().idxmax()

st.markdown(f"""
<div class="kpi-grid">
  <div class="kpi-card indigo">
    <div class="kpi-label">Total Revenue</div>
    <div class="kpi-value">{fmt_eur(total_rev)}</div>
    <div class="kpi-delta {delta_cls}">{delta_sym} {abs(delta):.1f}% vs prior half</div>
  </div>
  <div class="kpi-card emerald">
    <div class="kpi-label">Total Profit</div>
    <div class="kpi-value">{fmt_eur(total_profit)}</div>
    <div class="kpi-delta neutral">Avg margin {avg_margin:.1f}%</div>
  </div>
  <div class="kpi-card amber">
    <div class="kpi-label">Total Orders</div>
    <div class="kpi-value">{total_orders:,}</div>
    <div class="kpi-delta neutral">Top: {top_country}</div>
  </div>
  <div class="kpi-card rose">
    <div class="kpi-label">Top Category</div>
    <div class="kpi-value" style="font-size:1.2rem;padding-top:0.3rem">{top_category}</div>
    <div class="kpi-delta neutral">by revenue</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# ANOMALY DETECTION
# ─────────────────────────────────────────────
daily_anom = detect_anomalies(daily, anomaly_threshold)
n_anom = int(daily_anom["anomaly"].sum())

# ─────────────────────────────────────────────
# TRAIN PROPHET MODEL
# ─────────────────────────────────────────────
with st.spinner("Training Prophet model…"):
    try:
        model = Prophet(
            yearly_seasonality=yearly_seasonality,
            weekly_seasonality=weekly_seasonality,
            daily_seasonality=False,
            interval_width=interval_width,
            changepoint_prior_scale=changepoint_prior_scale,
            seasonality_prior_scale=seasonality_prior_scale,
        )
        model.fit(daily[["ds", "y"]])
        future   = model.make_future_dataframe(periods=periods, freq="D")
        forecast = model.predict(future)
    except Exception as e:
        st.error(f"Model training failed: {e}")
        st.stop()

# Metrics
merged = pd.merge(daily, forecast[["ds", "yhat"]], on="ds", how="inner")
mae_v  = mean_absolute_error(merged["y"], merged["yhat"])
rmse_v = np.sqrt(mean_squared_error(merged["y"], merged["yhat"]))
mape_v = np.mean(np.abs((merged["y"] - merged["yhat"]) / merged["y"].replace(0, np.nan))) * 100
ss_res = np.sum((merged["y"] - merged["yhat"]) ** 2)
ss_tot = np.sum((merged["y"] - merged["y"].mean()) ** 2)
r2_v   = max(0.0, 1 - ss_res / ss_tot) if ss_tot != 0 else 0.0

# ══════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════
tabs = st.tabs([
    "📈 Overview",
    "🌍 Geo & Segments",
    "🔮 Forecast",
    "📉 Components",
    "🚨 Anomalies",
    "📐 Metrics",
    "📦 Export",
])

# ── TAB 1: Overview ──────────────────────────
with tabs[0]:
    st.markdown('<div class="section-header"><div class="section-dot" style="background:#10b981"></div>Daily Revenue Over Time</div>', unsafe_allow_html=True)

    roll_window = st.slider("Rolling average window (days)", 3, 60, 14, key="roll")
    dp = daily.copy()
    dp["rolling"] = dp["y"].rolling(roll_window, center=True).mean()

    fig_hist = go.Figure()
    fig_hist.add_trace(go.Scatter(
        x=dp["ds"], y=dp["y"], mode="lines", name="Daily",
        line=dict(color="#6366f1", width=1.2),
        fill="tozeroy", fillcolor="rgba(99,102,241,0.06)"
    ))
    fig_hist.add_trace(go.Scatter(
        x=dp["ds"], y=dp["rolling"], mode="lines",
        name=f"{roll_window}d MA", line=dict(color="#34d399", width=2, dash="dot")
    ))
    anom_pts = daily_anom[daily_anom["anomaly"]]
    if not anom_pts.empty:
        fig_hist.add_trace(go.Scatter(
            x=anom_pts["ds"], y=anom_pts["y"], mode="markers", name="Anomaly",
            marker=dict(color="#f43f5e", size=9, symbol="x", line=dict(width=2))
        ))
    fig_hist.update_layout(title=f"Daily {y_label}", height=360, **PLOTLY_DARK,
                           legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=1.08))
    st.plotly_chart(fig_hist, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        # Monthly revenue bar
        df["month_str"] = df["date"].dt.to_period("M").astype(str)
        monthly = df.groupby("month_str")["order_value_EUR"].sum().reset_index()
        monthly.columns = ["Month", "Revenue"]
        fig_mo = px.bar(monthly, x="Month", y="Revenue", title="Monthly Revenue",
                        color="Revenue", color_continuous_scale=["#312e81","#6366f1","#a5b4fc"])
        fig_mo.update_layout(height=320, **PLOTLY_DARK, coloraxis_showscale=False,
                             xaxis_tickangle=-45)
        st.plotly_chart(fig_mo, use_container_width=True)

    with c2:
        # DOW avg
        df["dow"] = df["date"].dt.day_name()
        dow_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
        dow_avg = df.groupby("dow")["order_value_EUR"].mean().reindex(dow_order).reset_index()
        dow_avg.columns = ["Day", "Avg Revenue"]
        fig_dow = px.bar(dow_avg, x="Day", y="Avg Revenue", title="Avg Revenue by Day of Week",
                         color="Avg Revenue", color_continuous_scale=["#064e3b","#10b981","#6ee7b7"])
        fig_dow.update_layout(height=320, **PLOTLY_DARK, coloraxis_showscale=False)
        st.plotly_chart(fig_dow, use_container_width=True)

    with st.expander("🗃 Raw data preview (first 200 rows)"):
        st.dataframe(df.drop(columns=["month_str","dow"]).head(200), use_container_width=True)

# ── TAB 2: Geo & Segments ─────────────────────
with tabs[1]:
    st.markdown('<div class="section-header"><div class="section-dot" style="background:#f59e0b"></div>Revenue by Country</div>', unsafe_allow_html=True)

    country_rev = df.groupby("country").agg(
        Revenue=("order_value_EUR","sum"),
        Profit=("profit","sum"),
        Orders=("order_id","count"),
        Avg_Margin=("margin_pct","mean")
    ).reset_index().sort_values("Revenue", ascending=False)

    fig_country = px.bar(country_rev, x="country", y="Revenue",
                         color="Avg_Margin", color_continuous_scale="Viridis",
                         hover_data=["Profit","Orders","Avg_Margin"],
                         title="Revenue by Country (coloured by Avg Margin %)")
    fig_country.update_layout(height=360, **PLOTLY_DARK, xaxis_title="Country", yaxis_title="Revenue (EUR)")
    st.plotly_chart(fig_country, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        cat_rev = df.groupby("category")["order_value_EUR"].sum().reset_index()
        fig_cat = px.pie(cat_rev, names="category", values="order_value_EUR",
                         title="Revenue Share by Category",
                         color_discrete_sequence=COLORS, hole=0.45)
        fig_cat.update_layout(height=340, **PLOTLY_DARK)
        st.plotly_chart(fig_cat, use_container_width=True)

    with c2:
        dev_rev = df.groupby("device_type")["order_value_EUR"].sum().reset_index()
        fig_dev = px.pie(dev_rev, names="device_type", values="order_value_EUR",
                         title="Revenue Share by Device Type",
                         color_discrete_sequence=["#6366f1","#10b981","#f59e0b"], hole=0.45)
        fig_dev.update_layout(height=340, **PLOTLY_DARK)
        st.plotly_chart(fig_dev, use_container_width=True)

    st.markdown('<div class="section-header"><div class="section-dot" style="background:#a78bfa"></div>Category Trend Over Time</div>', unsafe_allow_html=True)
    cat_monthly = df.groupby([df["date"].dt.to_period("M").astype(str), "category"])["order_value_EUR"].sum().reset_index()
    cat_monthly.columns = ["Month", "Category", "Revenue"]
    fig_cat_trend = px.line(cat_monthly, x="Month", y="Revenue", color="Category",
                            title="Monthly Revenue by Category",
                            color_discrete_sequence=COLORS)
    fig_cat_trend.update_layout(height=380, **PLOTLY_DARK, xaxis_tickangle=-45,
                                legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=1.08))
    st.plotly_chart(fig_cat_trend, use_container_width=True)

    st.markdown('<div class="section-header"><div class="section-dot" style="background:#34d399"></div>Top Sales Managers & Reps</div>', unsafe_allow_html=True)
    m1, m2 = st.columns(2)
    with m1:
        mgr = df.groupby("sales_manager")["order_value_EUR"].sum().reset_index().sort_values("order_value_EUR", ascending=True).tail(10)
        fig_mgr = px.bar(mgr, x="order_value_EUR", y="sales_manager", orientation="h",
                         title="Top Sales Managers by Revenue", color_discrete_sequence=["#6366f1"])
        fig_mgr.update_layout(height=340, **PLOTLY_DARK, xaxis_title="Revenue (EUR)", yaxis_title="")
        st.plotly_chart(fig_mgr, use_container_width=True)
    with m2:
        rep = df.groupby("sales_rep")["order_value_EUR"].sum().reset_index().sort_values("order_value_EUR", ascending=True).tail(10)
        fig_rep = px.bar(rep, x="order_value_EUR", y="sales_rep", orientation="h",
                         title="Top Sales Reps by Revenue", color_discrete_sequence=["#10b981"])
        fig_rep.update_layout(height=340, **PLOTLY_DARK, xaxis_title="Revenue (EUR)", yaxis_title="")
        st.plotly_chart(fig_rep, use_container_width=True)

    st.markdown('<div class="section-header"><div class="section-dot" style="background:#fb923c"></div>Profit & Margin Analysis</div>', unsafe_allow_html=True)
    p1, p2 = st.columns(2)
    with p1:
        margin_cat = df.groupby("category")["margin_pct"].mean().reset_index().sort_values("margin_pct")
        fig_margin = px.bar(margin_cat, x="margin_pct", y="category", orientation="h",
                            title="Avg Profit Margin by Category",
                            color="margin_pct", color_continuous_scale=["#f43f5e","#fcd34d","#10b981"])
        fig_margin.update_layout(height=340, **PLOTLY_DARK, xaxis_title="Margin %", yaxis_title="",
                                 coloraxis_showscale=False)
        st.plotly_chart(fig_margin, use_container_width=True)
    with p2:
        fig_scatter = px.scatter(
            df.sample(min(500, len(df)), random_state=42),
            x="order_value_EUR", y="profit", color="category",
            size="margin_pct", hover_data=["country","sales_rep","device_type"],
            title="Order Value vs Profit (bubble = margin %)",
            color_discrete_sequence=COLORS, opacity=0.75
        )
        fig_scatter.update_layout(height=340, **PLOTLY_DARK,
                                  legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=1.1))
        st.plotly_chart(fig_scatter, use_container_width=True)

    with st.expander("📊 Country summary table"):
        st.dataframe(country_rev.round(2).reset_index(drop=True), use_container_width=True)

# ── TAB 3: Forecast ───────────────────────────
with tabs[2]:
    st.markdown(f'<div class="section-header"><div class="section-dot" style="background:#818cf8"></div>Prophet Forecast — {y_label}</div>', unsafe_allow_html=True)

    hist_fc = forecast[forecast["ds"] <= daily["ds"].max()]
    pred_fc = forecast[forecast["ds"] >  daily["ds"].max()]

    fig_fc = go.Figure()
    fig_fc.add_trace(go.Scatter(
        x=pd.concat([forecast["ds"], forecast["ds"][::-1]]),
        y=pd.concat([forecast["yhat_upper"], forecast["yhat_lower"][::-1]]),
        fill="toself", fillcolor="rgba(99,102,241,0.08)",
        line=dict(color="rgba(0,0,0,0)"),
        name=f"{int(interval_width*100)}% CI"
    ))
    fig_fc.add_trace(go.Scatter(
        x=hist_fc["ds"], y=hist_fc["yhat"], mode="lines", name="Fitted",
        line=dict(color="#6366f1", width=1.5, dash="dot")
    ))
    fig_fc.add_trace(go.Scatter(
        x=pred_fc["ds"], y=pred_fc["yhat"], mode="lines", name=f"Forecast (+{periods}d)",
        line=dict(color="#34d399", width=2.5)
    ))
    fig_fc.add_trace(go.Scatter(
        x=daily["ds"], y=daily["y"], mode="lines", name="Actual",
        line=dict(color="#f9fafb", width=1), opacity=0.7
    ))
    for cp in model.changepoints:
        fig_fc.add_vline(x=cp, line_width=0.6, line_dash="dot", line_color="rgba(251,146,60,0.35)")
    fig_fc.update_layout(title=f"{y_label} Forecast", height=450, **PLOTLY_DARK,
                         legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=1.08))
    st.plotly_chart(fig_fc, use_container_width=True)

    last_30_avg = daily["y"].iloc[-30:].mean() if len(daily) >= 30 else daily["y"].mean()
    next_30     = pred_fc["yhat"].iloc[:30] if len(pred_fc) >= 30 else pred_fc["yhat"]
    next_30_avg = next_30.mean() if len(next_30) > 0 else 0
    exp_chg     = ((next_30_avg - last_30_avg) / last_30_avg * 100) if last_30_avg != 0 else 0
    peak_date   = pred_fc.loc[pred_fc["yhat"].idxmax(), "ds"].strftime("%b %d, %Y") if len(pred_fc) > 0 else "N/A"
    chg_color   = "#10b981" if exp_chg >= 0 else "#f43f5e"
    chg_sym     = "▲" if exp_chg >= 0 else "▼"

    st.markdown(f"""
    <div style="display:flex;flex-wrap:wrap;gap:0;margin-top:1rem;">
      <div class="metric-chip">30d trailing avg <span>{fmt_eur(last_30_avg)}</span></div>
      <div class="metric-chip">Next 30d avg <span>{fmt_eur(next_30_avg)}</span></div>
      <div class="metric-chip">Expected change <span style="color:{chg_color}">{chg_sym}{abs(exp_chg):.1f}%</span></div>
      <div class="metric-chip">Peak forecast date <span>{peak_date}</span></div>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("📋 Forecast table (future only)"):
        out = pred_fc[["ds","yhat","yhat_lower","yhat_upper"]].copy()
        out.columns = ["Date","Forecast","Lower Bound","Upper Bound"]
        out[["Forecast","Lower Bound","Upper Bound"]] = out[["Forecast","Lower Bound","Upper Bound"]].round(2)
        st.dataframe(out, use_container_width=True)

# ── TAB 4: Components ─────────────────────────
with tabs[3]:
    st.markdown('<div class="section-header"><div class="section-dot" style="background:#f59e0b"></div>Forecast Decomposition</div>', unsafe_allow_html=True)

    comp_cols = [c for c in ["trend", "weekly", "yearly"] if c in forecast.columns]
    if comp_cols:
        fig_comp = make_subplots(rows=len(comp_cols), cols=1, shared_xaxes=True,
                                 vertical_spacing=0.06,
                                 subplot_titles=[c.title() for c in comp_cols])
        colors = ["#6366f1", "#34d399", "#f59e0b"]
        for i, comp in enumerate(comp_cols, 1):
            fig_comp.add_trace(go.Scatter(
                x=forecast["ds"], y=forecast[comp], mode="lines",
                name=comp.title(), line=dict(color=colors[i-1], width=2)
            ), row=i, col=1)
        fig_comp.update_layout(height=200 * len(comp_cols), showlegend=False, **PLOTLY_DARK)
        st.plotly_chart(fig_comp, use_container_width=True)

    st.markdown('<div class="section-header"><div class="section-dot" style="background:#fb923c"></div>Changepoint Magnitudes</div>', unsafe_allow_html=True)
    try:
        cp_deltas = model.params["delta"].mean(axis=0)
        cp_df = pd.DataFrame({"date": model.changepoints.values, "magnitude": cp_deltas})
        fig_cp = px.bar(cp_df, x="date", y="magnitude",
                        color="magnitude", color_continuous_scale=["#f43f5e","#1f1f1f","#10b981"],
                        title="Trend Changepoint Magnitudes")
        fig_cp.update_layout(height=280, **PLOTLY_DARK, coloraxis_showscale=False)
        st.plotly_chart(fig_cp, use_container_width=True)
    except Exception:
        st.info("Changepoint magnitudes not available for this model configuration.")

# ── TAB 5: Anomalies ─────────────────────────
with tabs[4]:
    st.markdown('<div class="section-header"><div class="section-dot" style="background:#f43f5e"></div>Anomaly Detection</div>', unsafe_allow_html=True)

    normal_pts = daily_anom[~daily_anom["anomaly"]]
    anom_pts2  = daily_anom[ daily_anom["anomaly"]]

    fig_az = go.Figure()
    fig_az.add_trace(go.Scatter(
        x=normal_pts["ds"], y=normal_pts["y"], mode="lines",
        name="Normal", line=dict(color="#6366f1", width=1.2)
    ))
    if not anom_pts2.empty:
        fig_az.add_trace(go.Scatter(
            x=anom_pts2["ds"], y=anom_pts2["y"], mode="markers", name="Anomaly",
            marker=dict(color="#f43f5e", size=11, symbol="diamond",
                        line=dict(color="#fff", width=1))
        ))
    fig_az.update_layout(title=f"Anomaly Scan — {y_label} (z > {anomaly_threshold})",
                         height=360, **PLOTLY_DARK)
    st.plotly_chart(fig_az, use_container_width=True)

    if n_anom > 0:
        st.markdown(f'<div class="warn-box">⚠ {n_anom} anomalies detected. Review the dates below.</div>', unsafe_allow_html=True)
        anom_tbl = daily_anom[daily_anom["anomaly"]][["ds","y","z_score"]].copy()
        anom_tbl.columns = ["Date", y_label, "Z-Score"]
        anom_tbl["Z-Score"] = anom_tbl["Z-Score"].round(2)
        anom_tbl["Severity"] = anom_tbl["Z-Score"].apply(
            lambda z: "🔴 High" if z > anomaly_threshold * 1.5 else "🟡 Medium"
        )
        st.dataframe(anom_tbl.reset_index(drop=True), use_container_width=True)
    else:
        st.markdown('<div class="info-box">✓ No anomalies detected at the current threshold.</div>', unsafe_allow_html=True)

# ── TAB 6: Metrics ────────────────────────────
with tabs[5]:
    st.markdown('<div class="section-header"><div class="section-dot" style="background:#34d399"></div>Model Performance Metrics</div>', unsafe_allow_html=True)

    st.markdown(f"""
    <div class="kpi-grid">
      <div class="kpi-card indigo">
        <div class="kpi-label">MAE</div>
        <div class="kpi-value">{fmt_num(mae_v)}</div>
        <div class="kpi-delta neutral">Mean Abs Error</div>
      </div>
      <div class="kpi-card emerald">
        <div class="kpi-label">RMSE</div>
        <div class="kpi-value">{fmt_num(rmse_v)}</div>
        <div class="kpi-delta neutral">Root Mean Sq Error</div>
      </div>
      <div class="kpi-card amber">
        <div class="kpi-label">MAPE</div>
        <div class="kpi-value">{mape_v:.1f}%</div>
        <div class="kpi-delta neutral">Mean Abs % Error</div>
      </div>
      <div class="kpi-card rose">
        <div class="kpi-label">R²</div>
        <div class="kpi-value">{r2_v:.3f}</div>
        <div class="kpi-delta neutral">Fit Quality</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    merged["residual"] = merged["y"] - merged["yhat"]
    fig_res = make_subplots(rows=1, cols=2,
                            subplot_titles=["Residuals Over Time", "Residual Distribution"])
    fig_res.add_trace(go.Scatter(
        x=merged["ds"], y=merged["residual"], mode="lines",
        line=dict(color="#818cf8", width=1.2), name="Residual"
    ), row=1, col=1)
    fig_res.add_hline(y=0, line_dash="dot", line_color="#6b7280", row=1, col=1)
    fig_res.add_trace(go.Histogram(
        x=merged["residual"], nbinsx=40, marker_color="#6366f1", name="Distribution"
    ), row=1, col=2)
    fig_res.update_layout(showlegend=False, height=320, **PLOTLY_DARK)
    st.plotly_chart(fig_res, use_container_width=True)

    if run_cv:
        st.markdown('<div class="section-header"><div class="section-dot" style="background:#f59e0b"></div>Cross-Validation</div>', unsafe_allow_html=True)
        with st.spinner("Running cross-validation…"):
            try:
                from prophet.diagnostics import cross_validation, performance_metrics
                n_days  = len(daily)
                initial = f"{max(30, n_days // 2)} days"
                period  = f"{max(7, n_days // 10)} days"
                df_cv   = cross_validation(model, initial=initial, period=period,
                                           horizon=cv_horizon, disable_tqdm=True)
                df_pm   = performance_metrics(df_cv)
                st.dataframe(df_pm.round(3), use_container_width=True)
                fig_cv = px.line(df_pm, x="horizon", y=["mae","rmse","mape"],
                                 title="CV Metrics vs Horizon",
                                 color_discrete_map={"mae":"#6366f1","rmse":"#34d399","mape":"#f59e0b"})
                fig_cv.update_layout(height=320, **PLOTLY_DARK)
                st.plotly_chart(fig_cv, use_container_width=True)
            except Exception as e:
                st.markdown(f'<div class="warn-box">⚠ Cross-validation failed: {e}</div>', unsafe_allow_html=True)

# ── TAB 7: Export ─────────────────────────────
with tabs[6]:
    st.markdown('<div class="section-header"><div class="section-dot" style="background:#a78bfa"></div>Export & Download</div>', unsafe_allow_html=True)

    forecast_csv = forecast[["ds","yhat","yhat_lower","yhat_upper"]].to_csv(index=False)
    anomaly_csv  = daily_anom.to_csv(index=False)
    metrics_csv  = pd.DataFrame([{"MAE": mae_v, "RMSE": rmse_v, "MAPE_pct": mape_v, "R2": r2_v}]).to_csv(index=False)
    filtered_csv = df.drop(columns=["month_str","dow"], errors="ignore").to_csv(index=False)
    country_csv  = country_rev.to_csv(index=False)

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w") as zf:
        zf.writestr("forecast.csv",      forecast_csv)
        zf.writestr("anomalies.csv",     anomaly_csv)
        zf.writestr("metrics.csv",       metrics_csv)
        zf.writestr("filtered_data.csv", filtered_csv)
        zf.writestr("country_summary.csv", country_csv)
    zip_buf.seek(0)

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.download_button("📥 Forecast CSV",    data=forecast_csv,  file_name="forecast.csv",      mime="text/csv", use_container_width=True)
    with c2:
        st.download_button("🚨 Anomalies CSV",   data=anomaly_csv,   file_name="anomalies.csv",     mime="text/csv", use_container_width=True)
    with c3:
        st.download_button("📐 Metrics CSV",     data=metrics_csv,   file_name="metrics.csv",       mime="text/csv", use_container_width=True)
    with c4:
        st.download_button("🗂 Filtered Data",   data=filtered_csv,  file_name="filtered_data.csv", mime="text/csv", use_container_width=True)
    with c5:
        st.download_button("📦 Download All ZIP", data=zip_buf,
                           file_name="forecastiq_export.zip", mime="application/zip", use_container_width=True)

    st.markdown('<div class="info-box">💡 Tip: Use the forecast CSV in Power BI, Tableau, or Looker for downstream reporting.</div>', unsafe_allow_html=True)