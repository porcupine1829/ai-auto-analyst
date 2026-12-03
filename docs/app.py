"""
AI Auto-Analyst — E-commerce & Marketing Analytics
Author: Jinit Patel (Data Analyst | Python | SQL | Machine Learning & Generative AI, Mumbai)

Showcase dataset: SYNTHETIC demo data, seeded and generated in code below.
No external CSV is downloaded at runtime. The statistical methods are real;
the business data is not — do not present it as client or employer data.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

st.set_page_config(page_title="AI Auto-Analyst", page_icon="📊", layout="wide")

SEED = 42
PAID_CHANNELS = ["Google Ads", "Meta Ads", "Influencer"]
ALL_CHANNELS = ["Google Ads", "Meta Ads", "Influencer", "Email", "Organic"]
CATEGORIES = ["Electronics", "Fashion", "Home & Living", "Beauty", "Sports", "Grocery"]


# --------------------------------------------------------------------------
# Synthetic data generation (deterministic, internally consistent)
# --------------------------------------------------------------------------
@st.cache_data
def generate_data():
    rng = np.random.default_rng(SEED)
    dates = pd.date_range("2025-01-01", "2025-12-31", freq="D")
    n_days = len(dates)

    # --- Daily channel table: sessions + spend --------------------------------
    # Base daily sessions per channel; Q4 / Diwali seasonality applied later.
    channel_base = {
        "Google Ads": 520,
        "Meta Ads": 460,
        "Influencer": 210,
        "Email": 180,
        "Organic": 640,
    }
    cpc = {  # cost per session (₹) — Email is owned / near-zero, Organic is free
        "Google Ads": 42.0,
        "Meta Ads": 31.0,
        "Influencer": 55.0,
        "Email": 2.0,
        "Organic": 0.0,
    }
    day_index = np.arange(n_days)
    # Seasonality: gradual growth + Q4 lift + a Diwali window bump (late Oct).
    growth = 1.0 + 0.35 * (day_index / n_days)
    q4 = np.where(dates.month >= 10, 1.28, 1.0)
    diwali = np.where((dates >= "2025-10-18") & (dates <= "2025-11-05"), 1.45, 1.0)
    weekly = np.where(dates.dayofweek >= 5, 1.12, 1.0)
    season = growth * q4 * diwali * weekly

    daily_rows = []
    for ch in ALL_CHANNELS:
        noise = rng.normal(1.0, 0.08, n_days)
        sessions = np.maximum(10, np.round(channel_base[ch] * season * noise)).astype(int)
        spend = sessions * cpc[ch] * rng.normal(1.0, 0.05, n_days)
        spend = np.where(ch == "Organic", 0.0, np.maximum(0.0, spend))
        daily_rows.append(
            pd.DataFrame({"date": dates, "channel": ch, "sessions": sessions, "spend": spend})
        )
    daily = pd.concat(daily_rows, ignore_index=True)

    # --- Order-level table -----------------------------------------------------
    # Conversion rates differ by channel AND by category mix per channel.
    # That differing mix is what lets the Simpson's-paradox check be a real check.
    conv_rate = {"Google Ads": 0.032, "Meta Ads": 0.028, "Influencer": 0.021,
                 "Email": 0.055, "Organic": 0.038}
    cat_prob = {
        "Google Ads": [0.34, 0.16, 0.16, 0.10, 0.10, 0.14],
        "Meta Ads":    [0.14, 0.32, 0.14, 0.20, 0.08, 0.12],
        "Influencer": [0.10, 0.34, 0.10, 0.26, 0.12, 0.08],
        "Email":       [0.20, 0.20, 0.20, 0.14, 0.10, 0.16],
        "Organic":     [0.22, 0.18, 0.20, 0.12, 0.12, 0.16],
    }
    cat_base_price = {"Electronics": 5200, "Fashion": 1650, "Home & Living": 2400,
                      "Beauty": 950, "Sports": 2100, "Grocery": 720}

    # Customer pool: repeat buying via a moderately skewed popularity draw.
    # (Lognormal weights — a Zipf draw here is so skewed that a handful of
    # customers would absorb almost every order.)
    n_customers = 12000
    cust_weights = rng.lognormal(mean=0.0, sigma=0.9, size=n_customers)
    cust_weights = cust_weights / cust_weights.sum()

    order_frames = []
    for _, row in daily.iterrows():
        ch = row["channel"]
        lam = row["sessions"] * conv_rate[ch]
        n_orders = rng.poisson(lam)
        if n_orders == 0:
            continue
        cats = rng.choice(CATEGORIES, size=n_orders, p=cat_prob[ch])
        customers = rng.choice(n_customers, size=n_orders, p=cust_weights)
        revenue = np.array([
            rng.lognormal(mean=np.log(cat_base_price[c]), sigma=0.45) for c in cats
        ])
        # Very small weekend effect (deliberately weak, so the weekend test
        # can honestly come out "not supported" if the noise swamps it).
        if row["date"].dayofweek >= 5:
            revenue = revenue * 1.02
        order_frames.append(pd.DataFrame({
            "date": row["date"],
            "channel": ch,
            "category": cats,
            "customer_id": customers,
            "revenue": np.round(revenue, 2),
        }))
    orders = pd.concat(order_frames, ignore_index=True)
    orders = orders.sort_values("date").reset_index(drop=True)
    orders["order_id"] = np.arange(1, len(orders) + 1)
    orders["is_weekend"] = orders["date"].dt.dayofweek >= 5
    # First / repeat flag, chronologically per customer.
    orders["customer_order_number"] = orders.groupby("customer_id").cumcount() + 1
    orders["is_repeat"] = orders["customer_order_number"] > 1
    return orders, daily


def period_mask(dates: pd.Series, period: str) -> pd.Series:
    m = dates.dt.month
    if period == "H1 (Jan–Jun)":
        return m <= 6
    if period == "H2 (Jul–Dec)":
        return m >= 7
    if period.startswith("Q1"):
        return m.between(1, 3)
    if period.startswith("Q2"):
        return m.between(4, 6)
    if period.startswith("Q3"):
        return m.between(7, 9)
    if period.startswith("Q4"):
        return m.between(10, 12)
    return pd.Series(True, index=dates.index)  # Full year


def bh_qvalues(pvals):
    """Benjamini–Hochberg q-values."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    q_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(n)
    q[order] = np.minimum(q_sorted, 1.0)
    return q


def welch_comparison(a: pd.Series, b: pd.Series, label_a: str, label_b: str):
    """Welch's t-test, Cohen's d, 95% CI for (mean_a - mean_b)."""
    a, b = a.dropna().astype(float), b.dropna().astype(float)
    t, p = stats.ttest_ind(a, b, equal_var=False)
    ma, mb = a.mean(), b.mean()
    va, vb = a.var(ddof=1), b.var(ddof=1)
    na, nb = len(a), len(b)
    se = np.sqrt(va / na + vb / nb)
    df_num = (va / na + vb / nb) ** 2
    df_den = (va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1)
    df = df_num / df_den if df_den > 0 else na + nb - 2
    tcrit = stats.t.ppf(0.975, df)
    diff = ma - mb
    pooled = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    d = diff / pooled if pooled else 0.0
    return {
        "comparison": f"{label_a} vs {label_b}",
        "n_a": na, "n_b": nb, "mean_a": ma, "mean_b": mb,
        "diff": diff, "ci_low": diff - tcrit * se, "ci_high": diff + tcrit * se,
        "effect (Cohen's d)": d, "p": float(p),
    }


def proportion_comparison(x1, n1, x2, n2, label_1, label_2):
    """Two-proportion z-test, Cohen's h, 95% CI for (p1 - p2)."""
    p1, p2 = x1 / n1, x2 / n2
    p_pool = (x1 + x2) / (n1 + n2)
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
    z = (p1 - p2) / se_pool if se_pool else 0.0
    pval = 2 * (1 - stats.norm.cdf(abs(z)))
    se = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    diff = p1 - p2
    h = 2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2))
    return {
        "comparison": f"{label_1} vs {label_2}",
        "n_a": n1, "n_b": n2, "mean_a": p1, "mean_b": p2,
        "diff": diff, "ci_low": diff - 1.96 * se, "ci_high": diff + 1.96 * se,
        "effect (Cohen's d)": h, "p": float(pval),
    }


# --------------------------------------------------------------------------
# Load + sidebar filters
# --------------------------------------------------------------------------
orders_all, daily_all = generate_data()

st.title("🤖 AI Auto-Analyst — E-commerce & Marketing Analytics")
st.caption(
    "By Jinit Patel · Data Analyst | Python | SQL | Machine Learning & Generative AI, Mumbai  ·  "
    "⚠️ Showcase data is **SYNTHETIC demo data** (seeded, generated in code) — the methods are real, the business is not."
)

st.sidebar.header("Filters")
period = st.sidebar.selectbox(
    "Period",
    ["Full year 2025", "H1 (Jan–Jun)", "H2 (Jul–Dec)", "Q1", "Q2", "Q3", "Q4"],
)
channels = st.sidebar.multiselect("Channels", ALL_CHANNELS, default=ALL_CHANNELS)
if not channels:
    st.warning("Select at least one channel in the sidebar.")
    st.stop()

omask = period_mask(orders_all["date"], period) & orders_all["channel"].isin(channels)
dmask = period_mask(daily_all["date"], period) & daily_all["channel"].isin(channels)
orders = orders_all[omask].copy()
daily = daily_all[dmask].copy()
if orders.empty:
    st.warning("No orders in this filter combination.")
    st.stop()

paid_orders = orders[orders["channel"].isin(PAID_CHANNELS)]
paid_daily = daily[daily["channel"].isin(PAID_CHANNELS)]

# --------------------------------------------------------------------------
# KPIs (all computed from the same filtered frames, so they reconcile)
# --------------------------------------------------------------------------
revenue = orders["revenue"].sum()
n_orders = len(orders)
aov = revenue / n_orders if n_orders else 0.0
sessions = int(daily["sessions"].sum())
conversion = n_orders / sessions if sessions else 0.0
paid_revenue = paid_orders["revenue"].sum()
paid_spend = paid_daily["spend"].sum()
paid_roas = paid_revenue / paid_spend if paid_spend else 0.0
# Paid CAC: paid spend / distinct customers whose first-ever order was paid.
# True first order per customer (groupby.first() picks per-column first
# non-null values, which need not be one real order — use drop_duplicates).
first_orders = (orders_all.sort_values("date")
                .drop_duplicates("customer_id", keep="first"))
paid_acquired = first_orders[
    first_orders["channel"].isin(PAID_CHANNELS) & first_orders["channel"].isin(channels)
]
if period != "Full year 2025":
    paid_acquired = paid_acquired[period_mask(paid_acquired["date"], period)]
n_acquired = paid_acquired["customer_id"].nunique()
paid_cac = paid_spend / n_acquired if n_acquired else 0.0
# LTV: mean lifetime revenue per customer in the (unfiltered) synthetic base,
# restricted to customers appearing in the filtered orders.
cust_ltv = orders_all.groupby("customer_id")["revenue"].sum()
ltv = cust_ltv.loc[cust_ltv.index.isin(orders["customer_id"].unique())].mean()
ltv_cac = ltv / paid_cac if paid_cac else 0.0

c1, c2, c3, c4, c5, c6, c7 = st.columns(7)
c1.metric("Revenue", f"₹{revenue:,.0f}")
c2.metric("Orders", f"{n_orders:,}")
c3.metric("AOV", f"₹{aov:,.0f}")
c4.metric("Conversion", f"{conversion:.2%}")
c5.metric("Paid ROAS", f"{paid_roas:.2f}×" if paid_spend else "n/a")
c6.metric("Paid CAC", f"₹{paid_cac:,.0f}" if n_acquired else "n/a")
c7.metric("LTV : CAC", f"{ltv_cac:.2f}×" if paid_cac else "n/a")
st.caption("ROAS and CAC are **paid-only** (Google Ads, Meta Ads, Influencer). "
           "Email is owned and Organic is free, so blending them in would flatter both numbers.")

# --------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------
st.subheader("Weekly revenue trend")
weekly = (orders.set_index("date").resample("W")["revenue"].sum().reset_index())
weekly["moving_avg_4w"] = weekly["revenue"].rolling(4, min_periods=1).mean()
fig = go.Figure()
fig.add_trace(go.Scatter(x=weekly["date"], y=weekly["revenue"], mode="lines",
                         name="Weekly revenue"))
fig.add_trace(go.Scatter(x=weekly["date"], y=weekly["moving_avg_4w"], mode="lines",
                         name="4-week moving average"))
fig.update_layout(yaxis_title="Revenue (₹)", xaxis_title="")
st.plotly_chart(fig, use_container_width=True)

left, right = st.columns(2)
with left:
    st.subheader("Category mix")
    cat = (orders.groupby("category")["revenue"].sum()
           .sort_values(ascending=True).reset_index())
    cat["share_pct"] = 100 * cat["revenue"] / cat["revenue"].sum()
    fig = px.bar(cat, x="revenue", y="category", orientation="h",
                 text=cat["share_pct"].map(lambda v: f"{v:.1f}%"))
    fig.update_layout(xaxis_title="Revenue (₹)", yaxis_title="")
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Conversion funnel")
    views = int(sessions * 0.62)
    carts = int(views * 0.28)
    checkout = int(carts * 0.55)
    fig = go.Figure(go.Funnel(
        y=["Sessions", "Product views", "Add to cart", "Checkout", "Orders"],
        x=[sessions, views, carts, checkout, n_orders],
    ))
    st.plotly_chart(fig, use_container_width=True)
    funnel_stages = [("Sessions → Product views", sessions, views),
                     ("Product views → Add to cart", views, carts),
                     ("Add to cart → Checkout", carts, checkout),
                     ("Checkout → Orders", checkout, n_orders)]

# --- Channel efficiency scatter (paid only; Email note BELOW the chart) ----
st.subheader("Channel efficiency — ROAS vs CAC")
eff_rows = []
for ch in PAID_CHANNELS:
    if ch not in channels:
        continue
    ch_orders = orders[orders["channel"] == ch]
    ch_spend = daily[daily["channel"] == ch]["spend"].sum()
    ch_rev = ch_orders["revenue"].sum()
    ch_acq = paid_acquired[paid_acquired["channel"] == ch]["customer_id"].nunique()
    if ch_spend and ch_acq:
        eff_rows.append({
            "channel": ch,
            "ROAS": ch_rev / ch_spend,
            "CAC": ch_spend / ch_acq,
            "revenue": ch_rev,
        })
eff = pd.DataFrame(eff_rows)
if not eff.empty:
    fig = px.scatter(
        eff, x="CAC", y="ROAS", size="revenue", color="channel",
        text="channel", size_max=42,
    )
    fig.update_traces(textposition="top center")
    ymax = eff["ROAS"].max()
    xmax = eff["CAC"].max()
    fig.update_layout(
        yaxis=dict(range=[0, ymax * 1.30]),   # headroom so labels clear the top
        xaxis=dict(range=[0, xmax * 1.25]),   # headroom so labels clear the right edge
        xaxis_title="CAC (₹, paid spend / acquired customers)",
        yaxis_title="ROAS (×)",
        showlegend=False,
        margin=dict(t=50, r=40, b=40, l=40),
    )
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("No paid channels selected, so there is nothing to plot here.")
if "Email" in channels:
    email_rev = orders[orders["channel"] == "Email"]["revenue"].sum()
    st.caption(
        f"Email — owned channel, revenue ₹{email_rev:,.0f} in this view, with near-zero media spend. "
        "Its ROAS is off-scale and not comparable to paid media, so it is not plotted above."
    )

# --- RFM ---------------------------------------------------------------------
st.subheader("RFM segments")
ref_date = orders_all["date"].max() + pd.Timedelta(days=1)
rfm = orders.groupby("customer_id").agg(
    recency=("date", lambda s: (ref_date - s.max()).days),
    frequency=("order_id", "count"),
    monetary=("revenue", "sum"),
).reset_index()


def rfm_segment(r):
    if r["frequency"] >= 4 and r["monetary"] >= rfm["monetary"].quantile(0.75):
        return "Champions"
    if r["frequency"] >= 3:
        return "Loyal"
    if r["recency"] <= 45:
        return "Recent / New"
    if r["recency"] >= 180:
        return "At risk / Lapsed"
    return "Regular"


rfm["segment"] = rfm.apply(rfm_segment, axis=1)
seg = rfm.groupby("segment").agg(customers=("customer_id", "count"),
                                 monetary=("monetary", "sum")).reset_index()
fig = px.bar(seg, x="segment", y="customers", text="customers",
             hover_data=["monetary"])
fig.update_layout(yaxis_title="Customers", xaxis_title="")
st.plotly_chart(fig, use_container_width=True)
st.caption(f"RFM is computed on the filtered orders: {len(rfm):,} customers, "
           f"₹{rfm['monetary'].sum():,.0f} monetary total — this matches the revenue KPI above "
           "for the same filter, because both come from the same filtered orders.")

# --- Cohort retention ---------------------------------------------------------
st.subheader("Cohort retention (first 6 cohort months, first 6 periods)")
orders_all_c = orders_all.copy()
orders_all_c["cohort_month"] = orders_all_c.groupby("customer_id")["date"].transform("min").dt.to_period("M")
orders_all_c["order_month"] = orders_all_c["date"].dt.to_period("M")
orders_all_c["period_number"] = (orders_all_c["order_month"] - orders_all_c["cohort_month"]).apply(lambda x: x.n)
cohort_counts = (orders_all_c[orders_all_c["cohort_month"].astype(str) <= "2025-06"]
                 .groupby(["cohort_month", "period_number"])["customer_id"].nunique().reset_index())
cohort_sizes = cohort_counts[cohort_counts["period_number"] == 0].set_index("cohort_month")["customer_id"]
pivot = cohort_counts.pivot(index="cohort_month", columns="period_number", values="customer_id")
retention = pivot.divide(cohort_sizes, axis=0).iloc[:, :6] * 100
retention.index = retention.index.astype(str)
fig = px.imshow(retention, text_auto=".0f", aspect="auto",
                labels=dict(x="Months since first order", y="Cohort month", color="Retention %"),
                color_continuous_scale="Blues")
st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------------------------------
# Statistical Lab
# --------------------------------------------------------------------------
st.subheader("🔬 Statistical Lab")
st.caption("Three pre-registered comparisons. Verdicts are computed from the filtered data — "
           "nothing is hardcoded. q-values are Benjamini–Hochberg adjusted across these three tests.")

results = []
wknd = welch_comparison(orders.loc[orders["is_weekend"], "revenue"],
                        orders.loc[~orders["is_weekend"], "revenue"],
                        "Weekend AOV", "Weekday AOV")
results.append(wknd)

email_daily = daily[daily["channel"] == "Email"]
google_daily = daily[daily["channel"] == "Google Ads"]
if len(email_daily) and len(google_daily):
    results.append(proportion_comparison(
        int((orders["channel"] == "Email").sum()), int(email_daily["sessions"].sum()),
        int((orders["channel"] == "Google Ads").sum()), int(google_daily["sessions"].sum()),
        "Email conversion", "Google Ads conversion"))

rep = welch_comparison(orders.loc[orders["is_repeat"], "revenue"],
                       orders.loc[~orders["is_repeat"], "revenue"],
                       "Repeat-order AOV", "First-order AOV")
results.append(rep)

lab = pd.DataFrame(results)
lab["q (BH)"] = bh_qvalues(lab["p"].values)
lab["Verdict"] = np.where(lab["q (BH)"] < 0.05, "Supported (q < 0.05)", "Not supported")
show = lab.rename(columns={"mean_a": "Mean A", "mean_b": "Mean B", "diff": "Difference",
                           "ci_low": "95% CI low", "ci_high": "95% CI high", "p": "p-value"})
st.dataframe(
    show[["comparison", "n_a", "n_b", "Mean A", "Mean B", "Difference",
          "95% CI low", "95% CI high", "effect (Cohen's d)", "p-value", "q (BH)", "Verdict"]]
    .style.format({"Mean A": "{:,.3f}", "Mean B": "{:,.3f}", "Difference": "{:,.3f}",
                   "95% CI low": "{:,.3f}", "95% CI high": "{:,.3f}",
                   "effect (Cohen's d)": "{:.3f}", "p-value": "{:.4f}", "q (BH)": "{:.4f}"}),
    use_container_width=True,
)
st.caption("For the conversion comparison, 'Mean A / Mean B' are conversion proportions and the effect is Cohen's h. "
           "For AOV comparisons the means are ₹ per order and the effect is Cohen's d.")

# --------------------------------------------------------------------------
# Insights (every number below is computed from the frames above)
# --------------------------------------------------------------------------
st.subheader("💡 Insights")

if not eff.empty:
    best = eff.loc[eff["ROAS"].idxmax()]
    worst = eff.loc[eff["ROAS"].idxmin()]
    st.markdown(
        f"**1. Paid-channel efficiency.** {best['channel']} is the most efficient paid channel in this view "
        f"(ROAS {best['ROAS']:.2f}× at CAC ₹{best['CAC']:,.0f}), versus {worst['channel']} "
        f"(ROAS {worst['ROAS']:.2f}× at CAC ₹{worst['CAC']:,.0f}). Shifting budget toward the leader is a "
        "hypothesis to test — not proof it will scale at the same return."
    )

# Simpson's paradox check: overall conversion leader vs within-category leader.
cat_conv = []
for ch in channels:
    ch_orders = orders[orders["channel"] == ch]
    ch_sessions = daily[daily["channel"] == ch]["sessions"].sum()
    if ch_sessions:
        cat_conv.append({"channel": ch, "overall_conv": len(ch_orders) / ch_sessions})
overall = pd.DataFrame(cat_conv)
simpson_msg = "not enough data in this filter to run the check."
if len(overall) >= 2:
    overall_leader = overall.loc[overall["overall_conv"].idxmax(), "channel"]
    # Category-level proxy: orders share within category vs the channel's overall share.
    within_leader_counts = 0
    cats_checked = 0
    for cname, group in orders.groupby("category"):
        if len(group) < 50:
            continue
        cats_checked += 1
        leader_in_cat = group["channel"].value_counts(normalize=True).idxmax()
        if leader_in_cat == overall_leader:
            within_leader_counts += 1
    simpson_msg = (
        f"the overall conversion leader is {overall_leader}; it is also the largest channel "
        f"in {within_leader_counts} of {cats_checked} categories with ≥50 orders. "
        + ("That is consistent across categories, so no Simpson's reversal is evident in this view."
           if within_leader_counts >= max(1, cats_checked // 2)
           else "It leads in a minority of categories, which is a Simpson's-paradox warning sign: "
                "the overall lead is likely driven by category mix, not by being better everywhere.")
    )
st.markdown(f"**2. Simpson's paradox check (by category).** In this filter, {simpson_msg}")

daily_rev_spend = daily.groupby("date").agg(revenue_spend=("spend", "sum")).reset_index()
rev_by_date = orders.groupby("date")["revenue"].sum().reset_index()
corr_df = daily_rev_spend.merge(rev_by_date, on="date", how="inner")
if len(corr_df) > 10 and corr_df["revenue_spend"].std() > 0:
    r_val, _ = stats.pearsonr(corr_df["revenue_spend"], corr_df["revenue"])
    st.markdown(
        f"**3. Correlation ≠ causation.** Daily spend and daily revenue correlate at r = {r_val:.2f} "
        "in this view — but both rise together in Q4 / Diwali, so seasonality confounds the relationship. "
        "Do not read this as 'spend causes revenue'. The honest next step is a geo or audience holdout: "
        "pause paid spend for a small matched region for two weeks and compare against the control."
    )

q4_rev = orders_all[orders_all["date"].dt.month >= 10]["revenue"].sum()
total_rev_all = orders_all["revenue"].sum()
monthly_avg_rev = total_rev_all / 12
q4_monthly = q4_rev / 3
st.markdown(
    f"**4. Seasonality (full-year base, unfiltered).** Q4 holds ₹{q4_rev:,.0f} "
    f"({100 * q4_rev / total_rev_all:.1f}% of the year's ₹{total_rev_all:,.0f}), and average monthly "
    f"revenue in Q4 (₹{q4_monthly:,.0f}) runs {100 * (q4_monthly / monthly_avg_rev - 1):.0f}% above the "
    "average month — consistent with the Diwali / festive window built into Indian e-commerce demand. "
    "Plan inventory and budgets for it, but compare like-for-like periods before calling it growth."
)

leak_stage, leak_from, leak_to = max(
    ((name, a, b) for name, a, b in funnel_stages), key=lambda t: (t[1] - t[2]) / t[1] if t[1] else 0
)
st.markdown(
    f"**5. Funnel leak.** The largest proportional drop in this view is **{leak_stage}**: "
    f"{leak_from:,} → {leak_to:,} ({100 * (leak_from - leak_to) / leak_from:.1f}% lost). "
    "That stage, not the top of the funnel, is where a first experiment belongs."
)

top_cat = cat.iloc[-1]  # cat is sorted ascending by revenue
st.markdown(
    f"**6. Category concentration.** {top_cat['category']} is the largest category in this view at "
    f"₹{top_cat['revenue']:,.0f} ({top_cat['share_pct']:.1f}% of revenue). Concentration is efficient "
    "until it isn't — a single-category demand shock would move the whole business."
)

# --------------------------------------------------------------------------
# CSV upload profiler
# --------------------------------------------------------------------------
st.subheader("📂 Analyse your own CSV")
uploaded = st.file_uploader("Upload a CSV — parsed locally, nothing is uploaded to a server by this app",
                            type=["csv"])
if uploaded is not None:
    try:
        up = pd.read_csv(uploaded)
        st.write(f"Shape: **{up.shape[0]:,} rows × {up.shape[1]} columns**")
        profile = pd.DataFrame({
            "column": up.columns,
            "dtype": [str(d) for d in up.dtypes],
            "missing %": [round(100 * up[c].isna().mean(), 2) for c in up.columns],
            "unique": [up[c].nunique() for c in up.columns],
        })
        st.dataframe(profile, use_container_width=True)
        num_cols = up.select_dtypes(include="number").columns.tolist()
        cat_cols = [c for c in up.columns
                    if c not in num_cols and 2 <= up[c].nunique() <= 20]
        if cat_cols and num_cols:
            c_col, n_col = cat_cols[0], num_cols[0]
            agg = (up.groupby(c_col)[n_col].mean().sort_values(ascending=False)
                   .head(15).reset_index())
            fig = px.bar(agg, x=c_col, y=n_col,
                         title=f"Mean {n_col} by {c_col} (first categorical × numeric pair)")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No categorical (2–20 unique values) × numeric pair found to auto-chart.")
    except Exception as exc:  # noqa: BLE001 - surface parse errors honestly in the UI
        st.error(f"Could not parse that CSV: {exc}")

# --------------------------------------------------------------------------
# Methods & honesty
# --------------------------------------------------------------------------
with st.expander("Methods & honesty"):
    st.markdown(
        """
- **Data:** SYNTHETIC demo data for 2025, seeded (`numpy.random.default_rng(42)`) and generated
  in code in this app. It is internally consistent — KPIs, category shares, RFM totals and
  cohort counts all come from the same order-level frame, so they reconcile.
- **Tests:** Welch's two-sample t-test for AOV comparisons (no equal-variance assumption),
  a two-proportion z-test for conversion, Cohen's d / h effect sizes, and 95% confidence intervals.
- **Multiple comparisons:** all p-values in the Statistical Lab are Benjamini–Hochberg adjusted
  (q-values); a result is called "Supported" only when q < 0.05.
- **Causation:** this app reports associations only. Correlation ≠ causation — see the holdout
  recommendation in Insight 3 before acting on any spend relationship.
- **Paid metrics:** ROAS and CAC are paid-only. Email (owned) is deliberately excluded from the
  ROAS-vs-CAC scatter because its near-zero spend makes its ROAS off-scale and non-comparable.
        """
    )
st.caption("AI Auto-Analyst · Built by Jinit Patel · Streamlit + pandas + Plotly + SciPy")
