# dashboard_app.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from datetime import datetime
from io import StringIO
from sklearn.preprocessing import MinMaxScaler

st.set_page_config(page_title="Small Business Dashboards", layout="wide")

# -----------------------
# Recommendation helpers
# -----------------------
from dataclasses import dataclass

@dataclass
class Rec:
    area: str        # "Sales", "Customers", "Web"
    priority: int    # 1 = highest
    action: str      # short imperative
    why: str         # brief evidence
    how: str         # concrete next step

def _pct_delta(a, b):
    import numpy as np
    if b is None or b == 0 or b is np.nan or pd.isna(b):
        return None
    return (a - b) / b

def _nice_pct(x):
    return f"{x:.1%}" if x is not None else "—"

def show_recs(title, recs):
    if not recs:
        return
    st.markdown(f"### 💡 {title}")
    for r in sorted(recs, key=lambda x: x.priority):
        with st.container(border=True):
            st.markdown(f"**[{r.area}]** {r.action}")
            st.caption(f"Why: {r.why}")
            st.write(f"How: {r.how}")

# -----------------------
# Helpers / Config
# -----------------------
SALES_REQUIRED_COLS = [
    "order_id","order_date","customer_id","product","category",
    "units","price","discount","channel","region"
]

CUSTOMERS_COLS = ["customer_id","signup_date","segment"]

WEB_COLS = [
    "date","sessions","users","bounce_rate",
    "avg_session_duration","pageviews","source","medium","conversions"
]

@st.cache_data(show_spinner=False)
def _parse_date(s):
    # robust parse: coerce errors to NaT
    return pd.to_datetime(s, errors="coerce", infer_datetime_format=True)

def validate_columns(df, required_cols, label):
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        st.error(f"Your **{label}** file is missing columns: {missing}")
        return False
    return True

def clean_sales(df):
    df = df.copy()
    df["order_date"] = _parse_date(df["order_date"])
    df["units"] = pd.to_numeric(df["units"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["discount"] = pd.to_numeric(df["discount"], errors="coerce").fillna(0.0)

    # Basic derived fields
    df["revenue"] = (df["units"] * df["price"]) * (1 - df["discount"])
    df["year"] = df["order_date"].dt.year
    df["month"] = df["order_date"].dt.to_period("M").astype(str)
    df["week"] = df["order_date"].dt.to_period("W").astype(str)
    df["day"] = df["order_date"].dt.date
    return df.dropna(subset=["order_id","order_date","customer_id"])

def clean_customers(df):
    df = df.copy()
    df["signup_date"] = _parse_date(df["signup_date"])
    return df.dropna(subset=["customer_id"])

def clean_web(df):
    df = df.copy()
    df["date"] = _parse_date(df["date"])
    numeric_cols = ["sessions","users","bounce_rate","avg_session_duration","pageviews","conversions"]
    for c in numeric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["month"] = df["date"].dt.to_period("M").astype(str)
    df["week"] = df["date"].dt.to_period("W").astype(str)
    df["day"] = df["date"].dt.date
    # Derived
    df["conv_rate"] = np.where(df["sessions"]>0, df["conversions"]/df["sessions"], np.nan)
    df["pages_per_session"] = np.where(df["sessions"]>0, df["pageviews"]/df["sessions"], np.nan)
    return df

def kpi_card(title, value, delta=None, help_text=None, fmt="{:,.0f}"):
    with st.container(border=True):
        st.caption(title)
        st.markdown(f"### {fmt.format(value) if value==value else '—'}")
        if delta is not None:
            st.write(f"Δ {delta}")
        if help_text:
            st.caption(help_text)

def period_selector(df_dates, date_col_name):
    min_d = df_dates[date_col_name].min()
    max_d = df_dates[date_col_name].max()
    c1, c2, c3 = st.columns([2,2,1])
    with c1:
        start = st.date_input("Start date", value=min_d.date() if pd.notna(min_d) else datetime.today().date())
    with c2:
        end = st.date_input("End date", value=max_d.date() if pd.notna(max_d) else datetime.today().date())
    with c3:
        grain = st.selectbox("Time grain", ["Daily","Weekly","Monthly"], index=2)
    return pd.to_datetime(start), pd.to_datetime(end), grain

def resample_sales(df, grain):
    df = df.set_index("order_date").sort_index()
    if grain=="Monthly":
        g = df.resample("MS").agg({"revenue":"sum","order_id":"nunique","units":"sum"})
    elif grain=="Weekly":
        g = df.resample("W-MON").agg({"revenue":"sum","order_id":"nunique","units":"sum"})
    else:
        g = df.resample("D").agg({"revenue":"sum","order_id":"nunique","units":"sum"})
    g = g.rename(columns={"order_id":"orders"})
    g["aov"] = np.where(g["orders"]>0, g["revenue"]/g["orders"], np.nan)
    return g.reset_index(names="date")

def cohort_retention(sales_df):
    # Order-level cohorts by customer first purchase month
    sdf = sales_df[["customer_id","order_date","revenue"]].copy()
    sdf["order_month"] = sdf["order_date"].values.astype("datetime64[M]")
    first = sdf.groupby("customer_id")["order_month"].min().rename("cohort")
    sdf = sdf.join(first, on="customer_id")
    sdf["period_number"] = ((sdf["order_month"].dt.year - sdf["cohort"].dt.year) * 12 +
                            (sdf["order_month"].dt.month - sdf["cohort"].dt.month))
    retention = (sdf.groupby(["cohort","period_number"])
                    .customer_id.nunique()
                    .reset_index(name="active_customers"))
    cohort_sizes = retention[retention["period_number"]==0][["cohort","active_customers"]] \
                        .rename(columns={"active_customers":"cohort_size"})
    retention = retention.merge(cohort_sizes, on="cohort", how="left")
    retention["retention"] = np.where(retention["cohort_size"]>0,
                                      retention["active_customers"]/retention["cohort_size"], np.nan)
    # pivot for heatmap
    heat = retention.pivot(index="cohort", columns="period_number", values="retention").sort_index()
    return heat

def rfm_segmentation(sales_df):
    # RFM per customer
    today = sales_df["order_date"].max() + pd.Timedelta(days=1)
    rfm = sales_df.groupby("customer_id").agg({
        "order_date": lambda x: (today - x.max()).days,  # Recency in days
        "order_id": "nunique",
        "revenue": "sum"
    }).rename(columns={"order_date":"Recency","order_id":"Frequency","revenue":"Monetary"}).reset_index()

    # Rank into quintiles
    rfm["R_quint"] = pd.qcut(rfm["Recency"].rank(method="first"), 5, labels=[5,4,3,2,1]).astype(int) # lower recency days -> higher score
    rfm["F_quint"] = pd.qcut(rfm["Frequency"].rank(method="first"), 5, labels=[1,2,3,4,5]).astype(int)
    rfm["M_quint"] = pd.qcut(rfm["Monetary"].rank(method="first"), 5, labels=[1,2,3,4,5]).astype(int)
    rfm["RFM_Score"] = rfm["R_quint"] + rfm["F_quint"] + rfm["M_quint"]
    return rfm

def simple_clv(sales_df, horizon_months=12):
    """Very simple CLV proxy: (avg monthly gross margin per cust) * horizon * retention factor.
       Assumes margin ~ 1 - average discount."""
    if sales_df.empty:
        return pd.DataFrame(columns=["customer_id","clv_estimate"])

    avg_disc = sales_df["discount"].fillna(0).mean()
    margin = max(0.0, 1 - avg_disc)
    monthly = (sales_df
               .assign(month=sales_df["order_date"].dt.to_period("M").astype(str))
               .groupby(["customer_id","month"])["revenue"].sum()
               .groupby("customer_id").mean()
               .rename("avg_monthly_rev").reset_index())
    # crude retention proxy from repeat rate
    repeats = (sales_df.groupby("customer_id")["order_id"].nunique() > 1).mean()
    retention_factor = 0.4 + 0.6*repeats  # between 0.4 and 1.0
    monthly["clv_estimate"] = monthly["avg_monthly_rev"] * margin * horizon_months * retention_factor
    return monthly[["customer_id","clv_estimate"]]

def percent_delta(curr, prev):
    if prev in [None, 0, np.nan] or pd.isna(prev):
        return "—"
    return f"{(curr - prev) / prev:.1%}"

# -----------------------
# UI: Sidebar
# -----------------------
st.sidebar.title("Data Uploads")
sales_file = st.sidebar.file_uploader("Sales CSV (required)", type=["csv"])
cust_file  = st.sidebar.file_uploader("Customers CSV (optional)", type=["csv"])
web_file   = st.sidebar.file_uploader("Web Analytics CSV (optional)", type=["csv"])

st.sidebar.markdown("---")
st.sidebar.caption("Expected columns")
with st.sidebar.expander("Sales"):
    st.code(", ".join(SALES_REQUIRED_COLS))
with st.sidebar.expander("Customers"):
    st.code(", ".join(CUSTOMERS_COLS))
with st.sidebar.expander("Web Analytics"):
    st.code(", ".join(WEB_COLS))

st.title("📊 Small Business Dashboards")
st.caption("Upload your data to view sales performance, customer trends, and web analytics.")

# -----------------------
# Load & Validate
# -----------------------
sales = customers = web = None
if sales_file:
    sales = pd.read_csv(sales_file)
    if validate_columns(sales, SALES_REQUIRED_COLS, "Sales"):
        sales = clean_sales(sales)
    else:
        sales = None

if cust_file:
    customers = pd.read_csv(cust_file)
    if validate_columns(customers, CUSTOMERS_COLS, "Customers"):
        customers = clean_customers(customers)
    else:
        customers = None

if web_file:
    web = pd.read_csv(web_file)
    if validate_columns(web, WEB_COLS, "Web Analytics"):
        web = clean_web(web)
    else:
        web = None

if sales is None:
    st.info("⬆️ Please upload a **Sales** CSV to begin.")
    st.stop()

# Join customers if available
if customers is not None:
    sales = sales.merge(customers[["customer_id","signup_date","segment"]], on="customer_id", how="left")

# -----------------------
# Global Filters
# -----------------------
st.subheader("Filters")
c1, c2, c3, c4 = st.columns(4)
with c1:
    regions = ["All"] + sorted([x for x in sales["region"].dropna().unique()])
    region_f = st.selectbox("Region", regions)
with c2:
    channels = ["All"] + sorted([x for x in sales["channel"].dropna().unique()])
    channel_f = st.selectbox("Channel", channels)
with c3:
    cats = ["All"] + sorted([x for x in sales["category"].dropna().unique()])
    cat_f = st.selectbox("Category", cats)
with c4:
    segs = ["All"] + sorted([x for x in sales.get("segment", pd.Series(dtype=str)).dropna().unique()])
    seg_f = st.selectbox("Customer Segment", segs)

mask = pd.Series([True]*len(sales))
if region_f != "All":  mask &= sales["region"].eq(region_f)
if channel_f != "All": mask &= sales["channel"].eq(channel_f)
if cat_f != "All":     mask &= sales["category"].eq(cat_f)
if seg_f != "All" and "segment" in sales.columns: mask &= sales["segment"].eq(seg_f)
sales_f = sales[mask].copy()

# Date range + grain
st.markdown("### Date Range")
start_d, end_d, grain = period_selector(sales_f, "order_date")
sales_f = sales_f[(sales_f["order_date"]>=start_d) & (sales_f["order_date"]<=end_d)]

# -----------------------
# KPIs
# -----------------------
st.markdown("## Overview KPIs")
series = resample_sales(sales_f, grain)
if len(series) == 0:
    st.warning("No sales in the selected range/filters.")
else:
    # Current vs previous period deltas (same # of rows back)
    curr_rev = series["revenue"].sum()
    curr_orders = series["orders"].sum()
    curr_units = series["units"].sum()
    curr_aov = (curr_rev / curr_orders) if curr_orders else np.nan

    half = len(series)//2
    prev_rev = series["revenue"].iloc[:half].sum() if half>0 else np.nan
    prev_orders = series["orders"].iloc[:half].sum() if half>0 else np.nan
    prev_units = series["units"].iloc[:half].sum() if half>0 else np.nan
    prev_aov = (prev_rev / prev_orders) if (half>0 and prev_orders>0) else np.nan

    c1, c2, c3, c4 = st.columns(4)
    kpi_card("Revenue", curr_rev, percent_delta(curr_rev, prev_rev), "Sum of sales", fmt="${:,.0f}")
    kpi_card("Orders", curr_orders, percent_delta(curr_orders, prev_orders), "Number of orders")
    kpi_card("Units", curr_units, percent_delta(curr_units, prev_units), "Units sold")
    kpi_card("AOV", curr_aov, percent_delta(curr_aov, prev_aov), "Average order value", fmt="${:,.2f}")

# -----------------------
# Sales Dashboard
# -----------------------
st.markdown("## 🛒 Sales Performance")

c1, c2 = st.columns([2,1])
with c1:
    fig = px.bar(series, x="date", y="revenue", title=f"{grain} Revenue")
    st.plotly_chart(fig, use_container_width=True)
with c2:
    fig2 = px.line(series, x="date", y="aov", title=f"{grain} AOV")
    st.plotly_chart(fig2, use_container_width=True)

c3, c4 = st.columns(2)
with c3:
    by_cat = sales_f.groupby("category", dropna=False)["revenue"].sum().sort_values(ascending=False).reset_index()
    fig3 = px.bar(by_cat, x="category", y="revenue", title="Revenue by Category")
    st.plotly_chart(fig3, use_container_width=True)
with c4:
    by_prod = sales_f.groupby("product", dropna=False)["revenue"].sum().sort_values(ascending=False).head(15).reset_index()
    fig4 = px.bar(by_prod, x="product", y="revenue", title="Top 15 Products by Revenue")
    st.plotly_chart(fig4, use_container_width=True)

c5, c6 = st.columns(2)
with c5:
    by_region = sales_f.groupby("region", dropna=False)["revenue"].sum().reset_index()
    fig5 = px.treemap(by_region, path=["region"], values="revenue", title="Revenue by Region")
    st.plotly_chart(fig5, use_container_width=True)
with c6:
    by_channel = sales_f.groupby("channel", dropna=False)["revenue"].sum().reset_index()
    fig6 = px.pie(by_channel, names="channel", values="revenue", title="Revenue Share by Channel", hole=0.45)
    st.plotly_chart(fig6, use_container_width=True)

st.divider()

# -----------------------
# Sales: rule-based suggestions
# -----------------------
sales_recs = []

if len(series) >= 3:
    # Trend & period deltas
    recent = series.tail(max(3, len(series)//4))
    prev = series.head(len(series) - len(recent)) if len(series) > len(recent) else None

    rev_now = recent["revenue"].sum()
    rev_prev = prev["revenue"].sum() if prev is not None and len(prev) else None
    rev_delta = _pct_delta(rev_now, rev_prev)

    if rev_delta is not None and rev_delta < -0.08:
        sales_recs.append(Rec(
            area="Sales",
            priority=1,
            action="Run a 2-week promo on top-converting channels.",
            why=f"Revenue down {_nice_pct(rev_delta)} vs prior period.",
            how="Target your highest AOV products with a limited-time offer; use email/paid search where your conversion is strongest."
        ))
    elif rev_delta is not None and rev_delta > 0.08:
        sales_recs.append(Rec(
            area="Sales",
            priority=3,
            action="Scale the channels/categories driving the growth.",
            why=f"Revenue up {_nice_pct(rev_delta)} vs prior period.",
            how="Increase budget or inventory allocation to the top 1–2 channels/categories in the last few periods."
        ))

    # AOV pressure
    aov_now = np.nanmean(recent["aov"])
    aov_prev = np.nanmean(prev["aov"]) if prev is not None and len(prev) else None
    aov_delta = _pct_delta(aov_now, aov_prev)

    if aov_delta is not None and aov_delta < -0.05:
        sales_recs.append(Rec(
            area="Sales",
            priority=2,
            action="Introduce bundles or cross-sell in cart to lift AOV.",
            why=f"AOV down {_nice_pct(aov_delta)} in recent period.",
            how="Offer ‘Buy together’ bundles and free-shipping thresholds just above current average order value."
        ))

# Concentration: category or product heavy
if "category" in sales_f.columns and not sales_f.empty:
    by_cat = sales_f.groupby("category", dropna=False)["revenue"].sum().sort_values(ascending=False)
    if len(by_cat) >= 2:
        top_share = by_cat.iloc[0] / by_cat.sum()
        if top_share >= 0.45:
            sales_recs.append(Rec(
                area="Sales",
                priority=3,
                action="Diversify revenue beyond a single category.",
                why=f"Top category = {top_share:.0%} of revenue.",
                how="Create adjacent bundles, push under-indexed categories in email, and test category-specific landing pages."
            ))

# Discount pressure
if "discount" in sales_f.columns and not sales_f.empty:
    avg_disc = sales_f["discount"].fillna(0).mean()
    if avg_disc >= 0.20:
        sales_recs.append(Rec(
            area="Sales",
            priority=2,
            action="Tighten blanket discounts; switch to targeted offers.",
            why=f"Average discount ~ {avg_disc:.0%}.",
            how="Use targeted coupons for low-LTV or win-back segments; keep full price for high-intent traffic."
        ))

# Region/channel whitespace
if "region" in sales_f.columns and "channel" in sales_f.columns:
    rev_by_region = sales_f.groupby("region", dropna=False)["revenue"].sum()
    if (rev_by_region == 0).any():
        zero_regs = ", ".join([str(k) for k, v in rev_by_region.items() if v == 0])
        sales_recs.append(Rec(
            area="Sales",
            priority=4,
            action="Test acquisition in whitespace regions.",
            why=f"No revenue in: {zero_regs}.",
            how="Run low-budget tests (paid social/search) with localized creative; measure CAC and first-purchase AOV."
        ))

show_recs("Sales Recommendations", sales_recs)

# -----------------------
# Customer Trends / Retention
# -----------------------
st.markdown("## 👥 Customer Trends & Retention")

# Repeat purchase rate, new vs returning
cust_orders = (sales_f.groupby("customer_id")["order_id"].nunique()).reset_index(name="orders_per_customer")
repeat_rate = (cust_orders["orders_per_customer"] > 1).mean() if len(cust_orders) else np.nan
new_cust = 0
returning_cust = 0
if customers is not None:
    first_order = (sales.groupby("customer_id")["order_date"].min().rename("first_order"))
    cohort_join = customers.set_index("customer_id").join(first_order, how="left").reset_index()
    in_range = cohort_join[(cohort_join["first_order"]>=start_d) & (cohort_join["first_order"]<=end_d)]
    new_cust = len(in_range)
returning_cust = int((cust_orders["orders_per_customer"] > 1).sum()) if len(cust_orders) else 0

c1, c2, c3 = st.columns(3)
kpi_card("Repeat Purchase Rate", repeat_rate if repeat_rate==repeat_rate else 0, fmt="{:.1%}")
kpi_card("New Customers (first order in range)", new_cust)
kpi_card("Returning Customers (≥2 orders)", returning_cust)

# Cohort retention heatmap
if len(sales) > 0:
    heat = cohort_retention(sales)
    heat_reset = heat.reset_index().melt(id_vars="cohort", var_name="Months from Cohort", value_name="Retention")
    fig7 = px.density_heatmap(heat_reset, x="Months from Cohort", y="cohort", z="Retention",
                              color_continuous_scale="Blues", title="Cohort Retention (Monthly)")
    fig7.update_yaxes(title="Cohort (YYYY-MM)")
    st.plotly_chart(fig7, use_container_width=True)

# RFM
rfm = rfm_segmentation(sales)
rfm_top = rfm.sort_values("RFM_Score", ascending=False).head(15)
c1, c2 = st.columns([2,1])
with c1:
    fig8 = px.scatter(rfm, x="Frequency", y="Monetary", size="Monetary", color="R_quint",
                      hover_data=["customer_id","Recency"], title="RFM Bubble Plot (F vs M)")
    st.plotly_chart(fig8, use_container_width=True)
with c2:
    st.dataframe(rfm_top.style.format({"Monetary":"${:,.0f}"}), use_container_width=True, height=380)

# Simple CLV
clv = simple_clv(sales)
if not clv.empty:
    clv_top = clv.merge(rfm, on="customer_id", how="left").sort_values("clv_estimate", ascending=False).head(15)
    fig9 = px.bar(clv_top, x="customer_id", y="clv_estimate", title="Top Estimated CLV (12-mo)")
    st.plotly_chart(fig9, use_container_width=True)

st.divider()

# -----------------------
# Customers: suggestions
# -----------------------
cust_recs = []

# Repeat rate (requires cust_orders from your existing code)
try:
    repeat_rate_val = repeat_rate  # from your earlier calculation
except NameError:
    # quick compute if not set
    cust_orders_tmp = sales_f.groupby("customer_id")["order_id"].nunique().reset_index(name="orders_per_customer")
    repeat_rate_val = (cust_orders_tmp["orders_per_customer"] > 1).mean() if len(cust_orders_tmp) else np.nan

if pd.notna(repeat_rate_val):
    if repeat_rate_val < 0.25:
        cust_recs.append(Rec(
            area="Customers",
            priority=1,
            action="Launch a post-purchase email/SMS flow with a timed offer.",
            why=f"Repeat purchase rate is low ({repeat_rate_val:.0%}).",
            how="Send replenishment reminders and 10–15% next-order incentive at 7/21/45 days based on product lifecycle."
        ))
    elif repeat_rate_val >= 0.45:
        cust_recs.append(Rec(
            area="Customers",
            priority=4,
            action="Introduce a simple loyalty program to lock in high repeaters.",
            why=f"Healthy repeat rate ({repeat_rate_val:.0%}).",
            how="Offer points for reviews/referrals and tiered perks (free shipping threshold, early access)."
        ))

# RFM: identify VIPs and at-risk segments if RFM exists
try:
    rfm_exists = rfm is not None and not rfm.empty
except NameError:
    rfm_exists = False

if rfm_exists:
    vip = rfm[rfm["RFM_Score"] >= 12]
    if len(vip) >= 1:
        cust_recs.append(Rec(
            area="Customers",
            priority=2,
            action="Create a VIP segment; offer exclusive bundles/new drops.",
            why=f"{len(vip)} high-value customers (RFM ≥ 12).",
            how="Sync VIP emails to your ESP and run high-margin exclusives; ask for UGC/reviews in return."
        ))
    lapsing = rfm[(rfm["R_quint"] <= 2) & (rfm["F_quint"] <= 3)]
    if len(lapsing) >= 5:
        cust_recs.append(Rec(
            area="Customers",
            priority=2,
            action="Win-back campaign for lapsing customers.",
            why=f"{len(lapsing)} customers show low recency & frequency.",
            how="Send a 2-touch win-back with social proof and time-limited incentive; exclude recent purchasers."
        ))

show_recs("Customer & Retention Recommendations", cust_recs)

# -----------------------
# Web Analytics Dashboard
# -----------------------
st.markdown("## 🌐 Web Analytics")
if web is None or web.empty:
    st.info("Optionally upload **Web Analytics** CSV to see traffic, conversion, bounce rate, and source/medium insights.")
else:
    # Filters align to selected date range
    web_f = web[(web["date"]>=start_d) & (web["date"]<=end_d)].copy()
    if web_f.empty:
        st.warning("No web analytics in the selected date range.")
    else:
        # KPIs
        total_sessions = web_f["sessions"].sum()
        total_users = web_f["users"].sum()
        total_conv = web_f["conversions"].sum()
        conv_rate = total_conv / total_sessions if total_sessions>0 else np.nan
        bounce = web_f["bounce_rate"].mean()
        pps = (web_f["pages_per_session"].mean())

        c1, c2, c3, c4 = st.columns(4)
        kpi_card("Sessions", total_sessions)
        kpi_card("Users", total_users)
        kpi_card("Conversion Rate", conv_rate if conv_rate==conv_rate else 0, fmt="{:.1%}")
        kpi_card("Bounce Rate (avg)", bounce if bounce==bounce else 0, fmt="{:.1%}")

        # Timeseries
        by_day = (web_f
                  .groupby("day")
                  .agg({"sessions":"sum","users":"sum","conversions":"sum"})
                  .reset_index())
        by_day["conv_rate"] = np.where(by_day["sessions"]>0, by_day["conversions"]/by_day["sessions"], np.nan)

        c5, c6 = st.columns(2)
        with c5:
            figw1 = px.line(by_day, x="day", y="sessions", title="Daily Sessions")
            st.plotly_chart(figw1, use_container_width=True)
        with c6:
            figw2 = px.line(by_day, x="day", y="conv_rate", title="Daily Conversion Rate")
            st.plotly_chart(figw2, use_container_width=True)

        # Source/Medium
        by_src = (web_f.groupby(["source","medium"], dropna=False)
                  .agg({"sessions":"sum","conversions":"sum"})
                  .reset_index())
        by_src["conv_rate"] = np.where(by_src["sessions"]>0, by_src["conversions"]/by_src["sessions"], np.nan)
        figw3 = px.scatter(by_src, x="sessions", y="conv_rate", size="sessions",
                           color="source", hover_data=["medium"],
                           title="Source/Medium Efficiency (bubble = sessions)")
        st.plotly_chart(figw3, use_container_width=True)

# -----------------------
# Web Analytics: suggestions
# -----------------------
web_recs = []
if "web_f" in locals() and web_f is not None and not web_f.empty:
    total_sessions = web_f["sessions"].sum()
    total_conv = web_f["conversions"].sum()
    conv_rate = total_conv / total_sessions if total_sessions > 0 else np.nan
    bounce = web_f["bounce_rate"].mean()

    if pd.notna(conv_rate) and conv_rate < 0.02:
        web_recs.append(Rec(
            area="Web",
            priority=1,
            action="Improve landing pages for top traffic sources.",
            why=f"Overall conversion rate is low ({conv_rate:.1%}).",
            how="Add social proof above the fold, tighten copy, reduce form fields, and match ad-to-page messaging."
        ))

    if pd.notna(bounce) and bounce > 0.55:
        web_recs.append(Rec(
            area="Web",
            priority=2,
            action="Cut or fix high-bounce pages/queries.",
            why=f"Average bounce rate is high ({bounce:.0%}).",
            how="Check GA4 for pages with high entrances + high bounce; improve load speed and first-screen relevance."
        ))

    # Source/medium efficiency
    by_src = (web_f.groupby(["source","medium"], dropna=False)
              .agg({"sessions":"sum","conversions":"sum"}).reset_index())
    by_src["conv_rate"] = np.where(by_src["sessions"] > 0,
                                   by_src["conversions"]/by_src["sessions"], np.nan)
    if not by_src.empty:
        # Scale best
        best = by_src[by_src["sessions"] >= by_src["sessions"].median()].sort_values("conv_rate", ascending=False).head(1)
        if len(best):
            s, m, cr = best.iloc[0]["source"], best.iloc[0]["medium"], best.iloc[0]["conv_rate"]
            if pd.notna(cr) and cr >= 0.03:
                web_recs.append(Rec(
                    area="Web",
                    priority=2,
                    action=f"Scale budget to {s}/{m}.",
                    why=f"Top source-medium converting at {cr:.1%}.",
                    how="Increase spend 15–25% for one week; monitor CAC/LTV; keep creatives consistent with landing pages."
                ))
        # Fix worst (high traffic, low conv)
        worst = by_src.sort_values(["sessions","conv_rate"], ascending=[False, True]).head(1)
        if len(worst):
            s, m, cr = worst.iloc[0]["source"], worst.iloc[0]["medium"], worst.iloc[0]["conv_rate"]
            if pd.notna(cr) and cr < 0.01 and worst.iloc[0]["sessions"] > 0:
                web_recs.append(Rec(
                    area="Web",
                    priority=3,
                    action=f"Pause or repair {s}/{m} traffic.",
                    why=f"Low conversion ({cr:.1%}) on meaningful volume.",
                    how="Audit keywords/audiences, tighten geo, or switch to retargeting until landing page is improved."
                ))

show_recs("Web Recommendations", web_recs)

# -----------------------
# Tables / Exports
# -----------------------
st.markdown("## 📄 Tables & Export")
with st.expander("Detailed Orders (filtered)"):
    st.dataframe(
        sales_f.sort_values("order_date", ascending=False).reset_index(drop=True),
        use_container_width=True, height=350
    )

# Downloadable summaries
summ_tabs = st.tabs(["Sales Summary CSV","RFM CSV","CLV CSV","Web Summary CSV"])
with summ_tabs[0]:
    # Sales summary by time grain
    st.download_button(
        label="Download Sales Time Series (CSV)",
        data=resample_sales(sales_f, grain).to_csv(index=False).encode("utf-8"),
        file_name="sales_time_series.csv",
        mime="text/csv"
    )
with summ_tabs[1]:
    st.download_button(
        label="Download RFM (CSV)",
        data=rfm.to_csv(index=False).encode("utf-8"),
        file_name="rfm.csv",
        mime="text/csv"
    )
with summ_tabs[2]:
    st.download_button(
        label="Download Estimated CLV (CSV)",
        data=clv.to_csv(index=False).encode("utf-8"),
        file_name="clv_estimates.csv",
        mime="text/csv"
    )
with summ_tabs[3]:
    if web is not None and not web.empty:
        web_sum = web.groupby(["month","source","medium"], dropna=False)\
                     .agg({"sessions":"sum","users":"sum","conversions":"sum","bounce_rate":"mean","pages_per_session":"mean"})\
                     .reset_index()
        st.download_button(
            label="Download Web Summary (CSV)",
            data=web_sum.to_csv(index=False).encode("utf-8"),
            file_name="web_summary.csv",
            mime="text/csv"
        )
    else:
        st.caption("Upload Web Analytics to enable this export.")

st.caption("Tip: Use the filters and date range to focus on campaigns, categories, or regions. Export CSVs to share or build presentations.")
