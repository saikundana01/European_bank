import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ----------------------------------------------------------------------------
# Page config
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Customer Engagement & Product Utilization Analytics",
    page_icon="🏦",
    layout="wide",
)

# ----------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("European_Bank.csv")
    # Year is constant / not useful analytically - drop if present
    if "Year" in df.columns:
        df = df.drop(columns=["Year"])
    return df


@st.cache_data
def enrich_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    median_balance = df["Balance"].median()
    median_salary = df["EstimatedSalary"].median()

    # Engagement segment (mutually exclusive)
    def classify(row):
        if row["IsActiveMember"] == 0 and row["Balance"] > median_balance:
            return "Inactive High-Balance"
        elif row["IsActiveMember"] == 1 and row["NumOfProducts"] == 1:
            return "Active Low-Product"
        elif row["IsActiveMember"] == 1:
            return "Active Engaged"
        else:
            return "Inactive Disengaged"

    df["EngagementSegment"] = df.apply(classify, axis=1)

    # Product group
    df["ProductGroup"] = np.where(df["NumOfProducts"] == 1, "Single-product", "Multi-product")

    # At-risk premium flag: inactive + above-median balance + above-median salary
    df["AtRiskPremium"] = (
        (df["IsActiveMember"] == 0)
        & (df["Balance"] > median_balance)
        & (df["EstimatedSalary"] > median_salary)
    )

    # Sticky customer flag: active + 2+ products + has credit card + tenure >= 3
    df["StickyCustomer"] = (
        (df["IsActiveMember"] == 1)
        & (df["NumOfProducts"] >= 2)
        & (df["HasCrCard"] == 1)
        & (df["Tenure"] >= 3)
    )

    # Relationship Strength Index (0-100 composite score)
    product_score = (df["NumOfProducts"].clip(upper=2) / 2.0) * 40  # cap benefit at 2 products
    active_score = df["IsActiveMember"] * 40
    card_score = df["HasCrCard"] * 20
    df["RelationshipStrengthIndex"] = (product_score + active_score + card_score).round(1)

    return df, median_balance, median_salary


try:
    raw_df = load_data()
    df, median_balance, median_salary = enrich_data(raw_df)
    data_error = None
except Exception as e:
    df = pd.DataFrame()
    median_balance = median_salary = 0
    data_error = str(e)

if data_error:
    st.error(f"Could not load European_Bank.csv: {data_error}")
    st.stop()

if df.empty:
    st.warning("Dataset loaded but contains no rows.")
    st.stop()

# ----------------------------------------------------------------------------
# Sidebar filters
# ----------------------------------------------------------------------------
st.sidebar.title("🔎 Filters")

engagement_choice = st.sidebar.selectbox(
    "Engagement status", ["All", "Active", "Inactive"], index=0
)

min_products = int(df["NumOfProducts"].min())
max_products = int(df["NumOfProducts"].max())
product_range = st.sidebar.slider(
    "Number of products",
    min_value=min_products,
    max_value=max_products,
    value=(min_products, max_products),
)

balance_threshold = st.sidebar.number_input(
    "Minimum balance",
    min_value=0.0,
    max_value=float(df["Balance"].max()),
    value=0.0,
    step=1000.0,
)

salary_threshold = st.sidebar.number_input(
    "Minimum estimated salary",
    min_value=0.0,
    max_value=float(df["EstimatedSalary"].max()),
    value=0.0,
    step=1000.0,
)

st.sidebar.markdown("---")
st.sidebar.caption(
    f"Dataset: {len(df):,} customers · Baseline churn rate: {df['Exited'].mean():.2%}"
)

# Apply filters
filtered = df.copy()
if engagement_choice == "Active":
    filtered = filtered[filtered["IsActiveMember"] == 1]
elif engagement_choice == "Inactive":
    filtered = filtered[filtered["IsActiveMember"] == 0]

filtered = filtered[
    (filtered["NumOfProducts"] >= product_range[0])
    & (filtered["NumOfProducts"] <= product_range[1])
    & (filtered["Balance"] >= balance_threshold)
    & (filtered["EstimatedSalary"] >= salary_threshold)
]

if filtered.empty:
    st.warning("No customers match the current filter combination. Try widening your filters.")
    st.stop()

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.title("🏦 Customer Engagement & Product Utilization Analytics")
st.caption("Retention strategy analytics for European Bank — engagement and product depth as churn drivers")

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Customers (filtered)", f"{len(filtered):,}")
k2.metric("Churn rate (filtered)", f"{filtered['Exited'].mean():.2%}")
k3.metric("Baseline churn rate", f"{df['Exited'].mean():.2%}")
active_churn = df.loc[df["IsActiveMember"] == 1, "Exited"].mean()
inactive_churn = df.loc[df["IsActiveMember"] == 0, "Exited"].mean()
err_ratio = inactive_churn / active_churn if active_churn > 0 else float("nan")
k4.metric("Engagement Retention Ratio", f"{err_ratio:.2f}x", help="Inactive churn rate ÷ active churn rate")
k5.metric("At-risk premium customers", f"{int(df['AtRiskPremium'].sum()):,}")

st.markdown("---")

# ----------------------------------------------------------------------------
# Tabs = the 4 required core modules
# ----------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 Engagement vs Churn",
        "🧩 Product Utilization",
        "🚩 Disengaged High-Value Detector",
        "💪 Retention Strength Scoring",
    ]
)

# --- Tab 1: Engagement vs churn overview -----------------------------------
with tab1:
    st.subheader("Engagement vs Churn Overview")
    col1, col2 = st.columns(2)

    with col1:
        seg_summary = (
            filtered.groupby("EngagementSegment")
            .agg(customers=("Exited", "size"), churn_rate=("Exited", "mean"))
            .reset_index()
            .sort_values("churn_rate", ascending=False)
        )
        fig = px.bar(
            seg_summary,
            x="EngagementSegment",
            y="churn_rate",
            color="churn_rate",
            color_continuous_scale="Reds",
            text=seg_summary["churn_rate"].map(lambda v: f"{v:.1%}"),
            labels={"churn_rate": "Churn rate", "EngagementSegment": "Segment"},
            title="Churn rate by engagement segment",
        )
        fig.update_layout(yaxis_tickformat=".0%", coloraxis_showscale=False)
        st.plotly_chart(fig, width='stretch')

    with col2:
        active_summary = (
            filtered.groupby("IsActiveMember")
            .agg(customers=("Exited", "size"), churn_rate=("Exited", "mean"))
            .reset_index()
        )
        active_summary["Status"] = active_summary["IsActiveMember"].map({1: "Active", 0: "Inactive"})
        fig2 = px.pie(
            active_summary,
            names="Status",
            values="customers",
            title="Customer mix: Active vs Inactive",
            hole=0.45,
        )
        st.plotly_chart(fig2, width='stretch')

    st.dataframe(
        seg_summary.rename(columns={"churn_rate": "Churn rate"}).style.format({"Churn rate": "{:.2%}"}),
        width='stretch',
    )

# --- Tab 2: Product utilization impact analysis -----------------------------
with tab2:
    st.subheader("Product Utilization Impact Analysis")
    col1, col2 = st.columns(2)

    with col1:
        prod_summary = (
            filtered.groupby("NumOfProducts")
            .agg(customers=("Exited", "size"), churn_rate=("Exited", "mean"))
            .reset_index()
        )
        fig3 = px.bar(
            prod_summary,
            x="NumOfProducts",
            y="churn_rate",
            text=prod_summary["churn_rate"].map(lambda v: f"{v:.1%}"),
            labels={"churn_rate": "Churn rate", "NumOfProducts": "Number of products"},
            title="Churn rate by number of products",
        )
        fig3.update_layout(yaxis_tickformat=".0%")
        fig3.update_xaxes(type="category")
        st.plotly_chart(fig3, width='stretch')

    with col2:
        pg_summary = (
            filtered.groupby("ProductGroup")
            .agg(customers=("Exited", "size"), churn_rate=("Exited", "mean"))
            .reset_index()
        )
        fig4 = px.bar(
            pg_summary,
            x="ProductGroup",
            y="churn_rate",
            color="ProductGroup",
            text=pg_summary["churn_rate"].map(lambda v: f"{v:.1%}"),
            labels={"churn_rate": "Churn rate", "ProductGroup": "Product group"},
            title="Single-product vs multi-product churn",
        )
        fig4.update_layout(yaxis_tickformat=".0%", showlegend=False)
        st.plotly_chart(fig4, width='stretch')

    st.info(
        "Churn is non-linear across product count: 2-product customers are the stickiest segment, "
        "while 3-4 product holders show sharply elevated churn — flag them for review rather than "
        "assuming more products always means more loyalty."
    )
    st.dataframe(
        prod_summary.rename(columns={"churn_rate": "Churn rate"}).style.format({"Churn rate": "{:.2%}"}),
        width='stretch',
    )

# --- Tab 3: High-value disengaged customer detector --------------------------
with tab3:
    st.subheader("High-Value Disengaged Customer Detector")
    st.caption(
        "Customers who are inactive but financially attractive (above-median balance and salary) — "
        "the highest silent-churn risk."
    )

    detector = filtered[filtered["AtRiskPremium"]].sort_values("Balance", ascending=False)

    d1, d2, d3 = st.columns(3)
    d1.metric("At-risk premium customers (in filter)", f"{len(detector):,}")
    d2.metric(
        "Churn rate in this group",
        f"{detector['Exited'].mean():.2%}" if len(detector) > 0 else "N/A",
    )
    d3.metric(
        "Share of filtered base",
        f"{len(detector) / len(filtered):.2%}" if len(filtered) > 0 else "N/A",
    )

    display_cols = [
        "CustomerId",
        "Surname",
        "Geography",
        "Age",
        "Balance",
        "EstimatedSalary",
        "NumOfProducts",
        "Tenure",
        "Exited",
    ]
    display_cols = [c for c in display_cols if c in detector.columns]

    if len(detector) > 0:
        st.dataframe(
            detector[display_cols].style.format(
                {"Balance": "{:,.2f}", "EstimatedSalary": "{:,.2f}"}
            ),
            width='stretch',
            height=420,
        )
    else:
        st.success("No at-risk premium customers match the current filters.")

# --- Tab 4: Retention strength scoring panels --------------------------------
with tab4:
    st.subheader("Retention Strength Scoring")

    col1, col2 = st.columns(2)
    with col1:
        sticky_count = int(filtered["StickyCustomer"].sum())
        sticky_churn = (
            filtered.loc[filtered["StickyCustomer"], "Exited"].mean() if sticky_count > 0 else np.nan
        )
        st.metric("Sticky customers (filtered)", f"{sticky_count:,}")
        st.metric(
            "Sticky customer churn rate",
            f"{sticky_churn:.2%}" if sticky_count > 0 else "N/A",
            help="Active + 2+ products + has credit card + tenure ≥ 3 years",
        )

        fig5 = px.histogram(
            filtered,
            x="RelationshipStrengthIndex",
            nbins=20,
            title="Distribution of Relationship Strength Index",
            labels={"RelationshipStrengthIndex": "Relationship Strength Index (0-100)"},
        )
        st.plotly_chart(fig5, width='stretch')

    with col2:
        bins = [0, 20, 40, 60, 80, 100.01]
        labels = ["0-20", "20-40", "40-60", "60-80", "80-100"]
        filtered_binned = filtered.copy()
        filtered_binned["RSI_Band"] = pd.cut(
            filtered_binned["RelationshipStrengthIndex"], bins=bins, labels=labels, right=False
        )
        rsi_summary = (
            filtered_binned.groupby("RSI_Band", observed=True)
            .agg(customers=("Exited", "size"), churn_rate=("Exited", "mean"))
            .reset_index()
        )
        fig6 = px.bar(
            rsi_summary,
            x="RSI_Band",
            y="churn_rate",
            text=rsi_summary["churn_rate"].map(lambda v: f"{v:.1%}"),
            labels={"churn_rate": "Churn rate", "RSI_Band": "Relationship Strength Index band"},
            title="Churn rate by Relationship Strength Index band",
        )
        fig6.update_layout(yaxis_tickformat=".0%")
        st.plotly_chart(fig6, width='stretch')

    st.caption(
        "Relationship Strength Index = weighted composite of product count (capped benefit at 2), "
        "active membership, and credit card ownership, scaled 0-100. Higher score should correspond "
        "to lower churn."
    )
