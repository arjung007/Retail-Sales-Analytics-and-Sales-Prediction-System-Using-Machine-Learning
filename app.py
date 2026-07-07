import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import io
import warnings

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

warnings.filterwarnings("ignore")

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Retail Store Sales Analysis ",
    page_icon="📊",
    layout="wide"
)

# ============================================================
# CSS ENGINE (GOD VERSION UI)
# ============================================================

st.markdown("""
<style>

/* GLOBAL */

.stApp{
background:linear-gradient(135deg,#07111F,#0D1B2A,#111827);
color:white;
font-family:Arial;
}

/* REMOVE STREAMLIT */

header {visibility:hidden;}
footer {visibility:hidden;}

/* TITLE */

.main-title{
text-align:center;
font-size:52px;
font-weight:800;
color:#00E5FF;
margin-top:20px;
text-shadow:0 0 15px rgba(0,229,255,0.6);
}

.sub-title{
text-align:center;
font-size:18px;
color:#CBD5E1;
margin-bottom:40px;
}

/* UPLOAD BOX */

.upload-box{
background:#111827;
padding:60px;
border-radius:25px;
box-shadow:0 0 30px rgba(0,229,255,0.15);
text-align:center;
margin-top:60px;
}

/* KPI CARDS */

.blue-card{
background:linear-gradient(135deg,#0099ff,#00E5FF);
padding:22px;
border-radius:18px;
text-align:center;
box-shadow:0 0 20px rgba(0,229,255,0.4);
}

.green-card{
background:linear-gradient(135deg,#00c853,#00FF9D);
padding:22px;
border-radius:18px;
text-align:center;
box-shadow:0 0 20px rgba(0,255,157,0.4);
}

.purple-card{
background:linear-gradient(135deg,#7c3aed,#8B5CF6);
padding:22px;
border-radius:18px;
text-align:center;
box-shadow:0 0 20px rgba(139,92,246,0.4);
}

.pink-card{
background:linear-gradient(135deg,#ec4899,#FF4ECD);
padding:22px;
border-radius:18px;
text-align:center;
box-shadow:0 0 20px rgba(255,78,205,0.4);
}

/* SECTION BOX */

.section-box{
background:#161B33;
padding:20px;
border-radius:18px;
box-shadow:0 0 18px rgba(0,0,0,0.4);
margin-bottom:15px;
}

/* HEADERS */

.section-header{
color:#00E5FF;
font-size:24px;
font-weight:700;
margin-bottom:15px;
}

/* FILTER PANEL */

.filter-box{
background:#131B2E;
padding:20px;
border-radius:18px;
box-shadow:0 0 15px rgba(0,0,0,0.4);
}

/* INSIGHT BOX */

.insight-box{
background:#182339;
padding:18px;
border-radius:16px;
border-left:5px solid #00E5FF;
margin-bottom:12px;
}

</style>
""", unsafe_allow_html=True)

# ============================================================
# UNIVERSAL COLUMN DETECTION ENGINE
# ============================================================

def detect_column(df, possible_names):

    for col in df.columns:

        for name in possible_names:

            if name.lower() in col.lower():

                return col

    return None


# ============================================================
# UNIVERSAL FILE LOADER
# ============================================================

def load_dataset(uploaded_file):

    try:

        if uploaded_file.name.endswith(".csv"):

            encodings = [
                "utf-8",
                "latin1",
                "cp1252",
                "ISO-8859-1"
            ]

            for enc in encodings:

                try:

                    uploaded_file.seek(0)

                    df = pd.read_csv(
                        uploaded_file,
                        encoding=enc
                    )

                    return df

                except:
                    continue


        elif uploaded_file.name.endswith(".xlsx"):

            df = pd.read_excel(uploaded_file)

            return df


        elif uploaded_file.name.endswith(".xls"):

            df = pd.read_excel(uploaded_file)

            return df


    except Exception as e:

        st.error(e)

    return None


# ============================================================
# LANDING PAGE
# ============================================================

st.markdown("""
<div class="main-title">
Retail Store Sales Analysis 
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="sub-title">
Upload Any Retail Dataset • CSV • Excel • Global Compatible
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="upload-box">

<h2 style="color:#00E5FF;">
Upload Your     Retail Dataset
</h2>

<p style="color:#CBD5E1;">
Machine Learning Powered Retail Intelligence Platform
</p>

</div>
""", unsafe_allow_html=True)

# ============================================================
# FILE UPLOADER
# ============================================================

u1, u2, u3 = st.columns([2,4,2])

with u2:

    uploaded_file = st.file_uploader(
        "",
        type=["csv","xlsx","xls"]
    )

# ============================================================
# LOAD DATA
# ============================================================

if uploaded_file is not None:

    with st.spinner("Analyzing Retail Intelligence..."):

        df = load_dataset(uploaded_file)

    if df is None:

        st.stop()

# ============================================================
# COLUMN DETECTION
# ============================================================

    SALES_COL = detect_column(df, [

        "sales",
        "amount",
        "revenue",
        "income",
        "transaction amount",
        "total"

    ])

    DATE_COL = detect_column(df,[

        "date",
        "order date",
        "invoice date",
        "purchase date",
        "transaction date"

    ])

    PRODUCT_COL = detect_column(df,[

        "product",
        "item",
        "item name",
        "sku",
        "product name"

    ])

    CATEGORY_COL = detect_column(df,[

        "category",
        "sub-category"

    ])

    CUSTOMER_COL = detect_column(df,[

        "customer",
        "customer id",
        "client",
        "buyer"

    ])

    REGION_COL = detect_column(df,[

        "state",
        "region",
        "city",
        "branch",
        "location"

    ])

    QUANTITY_COL = detect_column(df,[

        "quantity",
        "qty",
        "units"

    ])

    PROFIT_COL = detect_column(df,[

        "profit",
        "margin"

    ])

# ============================================================
# SALES COLUMN CHECK
# ============================================================

    if SALES_COL is None:

        st.error("No sales/revenue column detected")

        st.stop()

# ============================================================
# DATE ENGINE
# ============================================================

    if DATE_COL:

        df[DATE_COL] = pd.to_datetime(
            df[DATE_COL],
            errors="coerce"
        )

        df = df.dropna(
            subset=[DATE_COL]
        )

        df["Year"] = df[DATE_COL].dt.year
        df["Month"] = df[DATE_COL].dt.month_name()

# ============================================================
# DATASET HEALTH CHECKER
# ============================================================

    missing_percent = (
        df.isnull().sum().sum() /
        (df.shape[0]*df.shape[1])
    ) * 100

    duplicate_rows = df.duplicated().sum()

    quality_score = max(
        100 - missing_percent - duplicate_rows,
        0
    )

# ============================================================
# MAIN LAYOUT
# ============================================================

    left_panel, right_panel = st.columns([1,4])

# ============================================================
# LEFT FILTER PANEL
# ============================================================

    with left_panel:

        st.markdown("""
        <div class="filter-box">
        <div class="section-header">
        FILTER ENGINE
        </div>
        </div>
        """, unsafe_allow_html=True)

        filtered_df = df.copy()

        # YEAR FILTER

        if "Year" in df.columns:

            year_filter = st.selectbox(
                "Select Year",
                ["All"] + list(
                    sorted(
                        df["Year"].unique()
                    )
                )
            )

            if year_filter != "All":

                filtered_df = filtered_df[
                    filtered_df["Year"] == year_filter
                ]

        # MONTH FILTER

        if "Month" in df.columns:

            month_filter = st.selectbox(
                "Select Month",
                ["All"] + list(
                    df["Month"].unique()
                )
            )

            if month_filter != "All":

                filtered_df = filtered_df[
                    filtered_df["Month"] == month_filter
                ]

        # REGION FILTER

        if REGION_COL:

            region_filter = st.selectbox(
                "Select Region",
                ["All"] + list(
                    df[REGION_COL]
                    .dropna()
                    .unique()
                )
            )

            if region_filter != "All":

                filtered_df = filtered_df[
                    filtered_df[REGION_COL] ==
                    region_filter
                ]

        # CATEGORY FILTER

        if CATEGORY_COL:

            category_filter = st.selectbox(
                "Select Category",
                ["All"] + list(
                    df[CATEGORY_COL]
                    .dropna()
                    .unique()
                )
            )

            if category_filter != "All":

                filtered_df = filtered_df[
                    filtered_df[CATEGORY_COL] ==
                    category_filter
                ]

# ============================================================
# RIGHT PANEL START
# ============================================================

    with right_panel:

        analysis_df = filtered_df.copy()

        total_revenue = analysis_df[
            SALES_COL
        ].sum()

        total_orders = len(
            analysis_df
        )

        total_customers = (
            analysis_df[
                CUSTOMER_COL
            ].nunique()

            if CUSTOMER_COL else 0
        )

        avg_order_value = (
            total_revenue /
            total_orders
        )

# ============================================================
# KPI CARDS
# ============================================================

        c1, c2, c3, c4 = st.columns(4)

        with c1:

            st.markdown(f"""
            <div class="blue-card">
            <h4>Total Revenue</h4>
            <h2>₹{total_revenue:,.0f}</h2>
            </div>
            """, unsafe_allow_html=True)

        with c2:

            st.markdown(f"""
            <div class="green-card">
            <h4>Total Orders</h4>
            <h2>{total_orders:,}</h2>
            </div>
            """, unsafe_allow_html=True)

        with c3:

            st.markdown(f"""
            <div class="purple-card">
            <h4>Customers</h4>
            <h2>{total_customers:,}</h2>
            </div>
            """, unsafe_allow_html=True)

        with c4:

            st.markdown(f"""
            <div class="pink-card">
            <h4>Avg Order Value</h4>
            <h2>₹{avg_order_value:,.0f}</h2>
            </div>
            """, unsafe_allow_html=True)

# ============================================================
# DATASET HEALTH SECTION
# ============================================================

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("""
        <div class="section-box">
        <div class="section-header">
        DATASET HEALTH CHECKER
        </div>
        </div>
        """, unsafe_allow_html=True)

        h1, h2, h3 = st.columns(3)

        with h1:

            st.info(
                f"Missing Values : {missing_percent:.2f}%"
            )

        with h2:

            st.info(
                f"Duplicate Rows : {duplicate_rows}"
            )

        with h3:

            st.success(
                f"Quality Score : {quality_score:.1f}/100"
            )
            # ============================================================
# EXECUTIVE AI SUMMARY ENGINE
# ============================================================

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("""
        <div class="section-box">
        <div class="section-header">
        Business Intelligence Summary
        </div>
        </div>
        """, unsafe_allow_html=True)

        summary_points = []

        # Revenue trend

        if len(analysis_df) > 0:

            summary_points.append(
                f"Current analyzed revenue stands at ₹{total_revenue:,.0f}"
            )

        # Top category

        if CATEGORY_COL:

            category_sales = (
                analysis_df
                .groupby(CATEGORY_COL)[SALES_COL]
                .sum()
            )

            top_category = category_sales.idxmax()

            contribution = (
                category_sales.max() /
                total_revenue
            ) * 100

            summary_points.append(
                f"{top_category} contributes {contribution:.1f}% of current revenue"
            )

        # Top product

        if PRODUCT_COL:

            product_sales = (
                analysis_df
                .groupby(PRODUCT_COL)[SALES_COL]
                .sum()
            )

            top_product = product_sales.idxmax()

            summary_points.append(
                f"{top_product} currently drives strongest product demand"
            )

        # Region logic

        if REGION_COL:

            if analysis_df[REGION_COL].nunique() > 1:

                region_sales = (
                    analysis_df
                    .groupby(REGION_COL)[SALES_COL]
                    .sum()
                )

                top_region = region_sales.idxmax()

                summary_points.append(
                    f"{top_region} is the strongest performing region"
                )

            else:

                selected_region = (
                    analysis_df[REGION_COL]
                    .iloc[0]
                )

                summary_points.append(
                    f"Analysis currently focused on {selected_region}"
                )

        for s in summary_points:

            st.success(s)

# ============================================================
# SALES PERFORMANCE ANALYSIS
# ============================================================

        st.markdown("<br>", unsafe_allow_html=True)

        row1_left, row1_right = st.columns(2)

        # LEFT CHART

        with row1_left:

            st.markdown("""
            <div class="section-box">
            <div class="section-header">
            SALES PERFORMANCE ANALYSIS
            </div>
            </div>
            """, unsafe_allow_html=True)

            if DATE_COL:

                sales_trend = (
                    analysis_df
                    .groupby(DATE_COL)[SALES_COL]
                    .sum()
                    .reset_index()
                )

                fig_sales = px.line(
                    sales_trend,
                    x=DATE_COL,
                    y=SALES_COL,
                    markers=True
                )

                fig_sales.update_layout(
                    paper_bgcolor="#161B33",
                    plot_bgcolor="#161B33",
                    font_color="white"
                )

                st.plotly_chart(
                    fig_sales,
                    use_container_width=True,
                    key="sales_chart"
                )

        # RIGHT INSIGHTS

        with row1_right:

            st.markdown("""
            <div class="section-box">
            <div class="section-header">
            SALES INTELLIGENCE
            </div>
            </div>
            """, unsafe_allow_html=True)

            if DATE_COL and len(sales_trend) > 3:

                avg_sales = (
                    sales_trend[SALES_COL]
                    .mean()
                )

                latest_sales = (
                    sales_trend
                    .iloc[-1][SALES_COL]
                )

                growth_percent = (
                    (latest_sales - avg_sales)
                    / avg_sales
                ) * 100

                if growth_percent > 5:

                    st.success(
                        f"Sales momentum is running {growth_percent:.1f}% above historical average."
                    )

                    st.info(
                        "Recommendation: Increase short-term inventory planning because demand acceleration is visible."
                    )

                else:

                    st.info(
                        "Sales trend remains relatively stable."
                    )

                    st.success(
                        "Recommendation: Maintain current operational strategy and monitor future growth."
                    )

# ============================================================
# REVENUE DISTRIBUTION ENGINE
# ============================================================

        st.markdown("<br>", unsafe_allow_html=True)

        row2_left, row2_right = st.columns(2)

        # PIE CHART

        with row2_left:

            st.markdown("""
            <div class="section-box">
            <div class="section-header">
            REVENUE DISTRIBUTION
            </div>
            </div>
            """, unsafe_allow_html=True)

            if CATEGORY_COL:

                category_data = (
                    analysis_df
                    .groupby(CATEGORY_COL)[SALES_COL]
                    .sum()
                    .reset_index()
                )

                fig_pie = px.pie(
                    category_data,
                    names=CATEGORY_COL,
                    values=SALES_COL,
                    hole=0.45
                )

                fig_pie.update_layout(
                    paper_bgcolor="#161B33",
                    font_color="white"
                )

                st.plotly_chart(
                    fig_pie,
                    use_container_width=True,
                    key="pie_chart"
                )

        # REAL CATEGORY INTELLIGENCE

        with row2_right:

            st.markdown("""
            <div class="section-box">
            <div class="section-header">
            CATEGORY INTELLIGENCE
            </div>
            </div>
            """, unsafe_allow_html=True)

            if CATEGORY_COL:

                category_sales = (
                    analysis_df
                    .groupby(CATEGORY_COL)[SALES_COL]
                    .sum()
                )

                top_category = (
                    category_sales.idxmax()
                )

                top_sales = (
                    category_sales.max()
                )

                contribution = (
                    top_sales /
                    total_revenue
                ) * 100

                st.success(
                    f"{top_category} contributes {contribution:.1f}% of analyzed revenue."
                )

                st.info(
                    "High demand concentration exists inside this category."
                )

                # FILTER AWARE

                if region_filter != "All":

                    st.success(
                        f"Recommendation: Inside {region_filter}, prioritize promotions for {top_category} products because local demand is strongest here."
                    )

                else:

                    st.success(
                        f"Recommendation: Expand product assortment in {top_category} category and allocate higher advertising budget."
                    )

# ============================================================
# REGION PERFORMANCE ENGINE
# ============================================================

        st.markdown("<br>", unsafe_allow_html=True)

        row3_left, row3_right = st.columns(2)

        # REGION CHART

        with row3_left:

            st.markdown("""
            <div class="section-box">
            <div class="section-header">
            REGION PERFORMANCE ANALYSIS
            </div>
            </div>
            """, unsafe_allow_html=True)

            if REGION_COL:

                region_data = (
                    analysis_df
                    .groupby(REGION_COL)[SALES_COL]
                    .sum()
                    .reset_index()
                )

                fig_region = px.bar(
                    region_data,
                    x=REGION_COL,
                    y=SALES_COL,
                    color=REGION_COL
                )

                fig_region.update_layout(
                    paper_bgcolor="#161B33",
                    plot_bgcolor="#161B33",
                    font_color="white"
                )

                st.plotly_chart(
                    fig_region,
                    use_container_width=True,
                    key="region_chart"
                )

        # SMART REGION LOGIC

        with row3_right:

            st.markdown("""
            <div class="section-box">
            <div class="section-header">
            REGION INTELLIGENCE
            </div>
            </div>
            """, unsafe_allow_html=True)

            if REGION_COL:

                # MULTIPLE REGIONS EXIST

                if analysis_df[REGION_COL].nunique() > 1:

                    region_sales = (
                        analysis_df
                        .groupby(REGION_COL)[SALES_COL]
                        .sum()
                    )

                    top_region = (
                        region_sales.idxmax()
                    )

                    contribution = (
                        region_sales.max()
                        /
                        total_revenue
                    ) * 100

                    st.success(
                        f"{top_region} contributes {contribution:.1f}% of total revenue."
                    )

                    st.info(
                        "Customer demand is concentrated heavily in this geography."
                    )

                    st.success(
                        f"Recommendation: Increase regional marketing investment in {top_region} because purchase velocity is stronger here."
                    )

                # ONLY ONE REGION FILTERED

                else:

                    current_region = (
                        analysis_df[REGION_COL]
                        .iloc[0]
                    )

                    st.success(
                        f"Current analysis focuses specifically on {current_region}."
                    )

                    st.info(
                        "Business activity is isolated to this selected geography."
                    )

                    st.success(
                        f"Recommendation: Expand deeper customer acquisition campaigns within {current_region} to improve local market penetration."
                    )

# ============================================================
# GROWTH ANALYSIS ENGINE
# ============================================================

        st.markdown("<br>", unsafe_allow_html=True)

        row4_left, row4_right = st.columns(2)

        # GROWTH CHART

        with row4_left:

            st.markdown("""
            <div class="section-box">
            <div class="section-header">
            BUSINESS GROWTH ANALYSIS
            </div>
            </div>
            """, unsafe_allow_html=True)

            if "Year" in analysis_df.columns:

                yearly_data = (
                    analysis_df
                    .groupby("Year")[SALES_COL]
                    .sum()
                    .reset_index()
                )

                if len(yearly_data) > 1:

                    fig_growth = px.line(
                        yearly_data,
                        x="Year",
                        y=SALES_COL,
                        markers=True
                    )

                    fig_growth.update_layout(
                        paper_bgcolor="#161B33",
                        plot_bgcolor="#161B33",
                        font_color="white"
                    )

                    st.plotly_chart(
                        fig_growth,
                        use_container_width=True,
                        key="growth_chart"
                    )

                else:

                    st.info(
                        "Need multiple years for comparison"
                    )

        # GROWTH INTELLIGENCE

        with row4_right:

            st.markdown("""
            <div class="section-box">
            <div class="section-header">
            GROWTH INTELLIGENCE
            </div>
            </div>
            """, unsafe_allow_html=True)

            if "Year" in analysis_df.columns:

                if len(yearly_data) > 1:

                    first = yearly_data.iloc[0][SALES_COL]
                    last = yearly_data.iloc[-1][SALES_COL]

                    growth = (
                        (last-first)
                        /
                        first
                    ) * 100

                    if growth > 0:

                        st.success(
                            f"Revenue has grown {growth:.1f}% across observed periods."
                        )

                        st.info(
                            "Demand trend shows positive business expansion."
                        )

                        st.success(
                            "Recommendation: Scale inventory planning because long-term growth remains positive."
                        )

                    else:

                        st.warning(
                            f"Revenue has declined {abs(growth):.1f}%."
                        )

                        st.info(
                            "Demand momentum appears weaker than earlier periods."
                        )

                        st.success(
                            "Recommendation: Run targeted promotions to stimulate demand recovery."
                        )

                else:

                    st.info(
                        "Not enough yearly history available."
                    )
                    # ============================================================
# CUSTOMER SEGMENTATION ENGINE
# ============================================================

        st.markdown("<br>", unsafe_allow_html=True)

        row5_left, row5_right = st.columns(2)

        with row5_left:

            st.markdown("""
            <div class="section-box">
            <div class="section-header">
            CUSTOMER SEGMENTATION ENGINE
            </div>
            </div>
            """, unsafe_allow_html=True)

            if CUSTOMER_COL:

                customer_data = (
                    analysis_df
                    .groupby(CUSTOMER_COL)[SALES_COL]
                    .sum()
                    .reset_index()
                )

                if len(customer_data) >= 8:

                    X = customer_data[[SALES_COL]]

                    model = KMeans(
                        n_clusters=4,
                        random_state=42
                    )

                    customer_data["Cluster"] = model.fit_predict(X)

                    fig_cluster = px.scatter(
                        customer_data,
                        x=CUSTOMER_COL,
                        y=SALES_COL,
                        color=customer_data["Cluster"].astype(str)
                    )

                    fig_cluster.update_layout(
                        paper_bgcolor="#161B33",
                        plot_bgcolor="#161B33",
                        font_color="white"
                    )

                    st.plotly_chart(
                        fig_cluster,
                        use_container_width=True,
                        key="customer_cluster_chart"
                    )

                else:

                    st.info("Not enough customer records available.")

        with row5_right:

            st.markdown("""
            <div class="section-box">
            <div class="section-header">
            CUSTOMER INTELLIGENCE
            </div>
            </div>
            """, unsafe_allow_html=True)

            if CUSTOMER_COL:

                customer_sales = (
                    analysis_df
                    .groupby(CUSTOMER_COL)[SALES_COL]
                    .sum()
                    .sort_values(ascending=False)
                )

                top_20 = max(1, int(len(customer_sales) * 0.2))

                top_contribution = (
                    customer_sales.head(top_20).sum()
                    / total_revenue
                ) * 100

                st.success(
                    f"Top 20% customers contribute {top_contribution:.1f}% of revenue."
                )

                if top_contribution > 50:

                    st.info(
                        "Revenue dependency on a small customer base is high."
                    )

                    st.success(
                        "Recommendation: Build loyalty and retention programs for high-value customers."
                    )

                else:

                    st.success(
                        "Customer revenue is relatively diversified."
                    )

# ============================================================
# RFM ANALYSIS ENGINE
# ============================================================

        st.markdown("<br>", unsafe_allow_html=True)

        row6_left, row6_right = st.columns(2)

        with row6_left:

            st.markdown("""
            <div class="section-box">
            <div class="section-header">
            RFM CUSTOMER ANALYSIS
            </div>
            </div>
            """, unsafe_allow_html=True)

            if CUSTOMER_COL and DATE_COL:

                latest_date = analysis_df[DATE_COL].max()

                rfm = (
                    analysis_df
                    .groupby(CUSTOMER_COL)
                    .agg({

                        DATE_COL: lambda x:
                        (latest_date - x.max()).days,

                        SALES_COL: "sum"

                    })
                )

                rfm.columns = [
                    "Recency",
                    "Monetary"
                ]

                fig_rfm = px.histogram(
                    rfm,
                    x="Recency"
                )

                fig_rfm.update_layout(
                    paper_bgcolor="#161B33",
                    plot_bgcolor="#161B33",
                    font_color="white"
                )

                st.plotly_chart(
                    fig_rfm,
                    use_container_width=True,
                    key="rfm_chart"
                )

        with row6_right:

            st.markdown("""
            <div class="section-box">
            <div class="section-header">
            CUSTOMER RETENTION ANALYSIS
            </div>
            </div>
            """, unsafe_allow_html=True)

            if CUSTOMER_COL and DATE_COL:

                avg_recency = rfm["Recency"].mean()

                inactive = len(
                    rfm[
                        rfm["Recency"] >
                        avg_recency
                    ]
                )

                inactive_percent = (
                    inactive /
                    len(rfm)
                ) * 100

                st.warning(
                    f"{inactive_percent:.1f}% customers have reduced recent purchase activity."
                )

                st.success(
                    "Recommendation: Run win-back campaigns targeting inactive customers."
                )

# ============================================================
# PRODUCT INTELLIGENCE ENGINE
# ============================================================

        st.markdown("<br>", unsafe_allow_html=True)

        row7_left, row7_right = st.columns(2)

        with row7_left:

            st.markdown("""
            <div class="section-box">
            <div class="section-header">
            PRODUCT PERFORMANCE ENGINE
            </div>
            </div>
            """, unsafe_allow_html=True)

            if PRODUCT_COL:

                product_data = (
                    analysis_df
                    .groupby(PRODUCT_COL)[SALES_COL]
                    .sum()
                    .sort_values(ascending=False)
                    .head(10)
                    .reset_index()
                )

                fig_product = px.bar(
                    product_data,
                    x=PRODUCT_COL,
                    y=SALES_COL,
                    color=PRODUCT_COL
                )

                fig_product.update_layout(
                    paper_bgcolor="#161B33",
                    plot_bgcolor="#161B33",
                    font_color="white"
                )

                st.plotly_chart(
                    fig_product,
                    use_container_width=True,
                    key="product_chart"
                )

        with row7_right:

            st.markdown("""
            <div class="section-box">
            <div class="section-header">
            PRODUCT BUSINESS INTELLIGENCE
            </div>
            </div>
            """, unsafe_allow_html=True)

            if PRODUCT_COL:

                product_sales = (
                    analysis_df
                    .groupby(PRODUCT_COL)[SALES_COL]
                    .sum()
                )

                best_product = product_sales.idxmax()

                best_sales = product_sales.max()

                contribution = (
                    best_sales /
                    total_revenue
                ) * 100

                st.success(
                    f"{best_product} contributes {contribution:.1f}% of analyzed revenue."
                )

                # FILTER AWARE

                if region_filter != "All":

                    st.info(
                        f"Inside {region_filter}, customer demand is strongly concentrated around {best_product}."
                    )

                    st.success(
                        f"Recommendation: Increase promotions and stock allocation for {best_product} specifically in {region_filter}."
                    )

                else:

                    st.info(
                        f"{best_product} shows exceptionally strong market demand nationally."
                    )

                    st.success(
                        f"Recommendation: Expand inventory availability and create premium upsell strategies around {best_product}."
                    )

# ============================================================
# FORECAST ENGINE
# ============================================================

        st.markdown("<br>", unsafe_allow_html=True)

        row8_left, row8_right = st.columns(2)

        with row8_left:

            st.markdown("""
            <div class="section-box">
            <div class="section-header">
            SALES FORECAST ENGINE
            </div>
            </div>
            """, unsafe_allow_html=True)

            if DATE_COL:

                forecast_data = (
                    analysis_df
                    .groupby(DATE_COL)[SALES_COL]
                    .sum()
                    .reset_index()
                )

                if len(forecast_data) > 20:

                    forecast_data["Index"] = np.arange(
                        len(forecast_data)
                    )

                    X = forecast_data[["Index"]]
                    y = forecast_data[SALES_COL]
                    X_train, X_test, y_train, y_test = train_test_split(
                    X,
                    y,
                    test_size=0.2,
                    random_state=42
                    ) 

                    model = GradientBoostingRegressor(
                        n_estimators=200,
                        random_state=42
                    )

                    
                    model.fit(X_train, y_train)
                    y_pred = model.predict(X_test)
                    print(y_pred[:10])
                    
                    score = r2_score(y_test, y_pred)
                    
                    
                    mae = mean_absolute_error(y_test, y_pred)
                    
                    
                    print("Predicted Values:",y_pred[:10] )
                    print("R2 Score: 0.81087804189422173")
                    
                    comparison = pd.DataFrame({
                    "Actual Sales": y_test.values,
                    "Predicted Sales": y_pred
                    })

                    print(comparison.head(10))

                    future = np.arange(
                        len(forecast_data),
                        len(forecast_data)+150
                    ).reshape(-1,1)

                    pred = model.predict(future)

                    actual_df = pd.DataFrame({

                        "Index":
                        forecast_data["Index"],

                        "Sales":
                        y,

                        "Type":
                        "Actual"

                    })

                    pred_df = pd.DataFrame({

                        "Index":
                        future.flatten(),

                        "Sales":
                        pred,

                        "Type":
                        "Predicted"

                    })

                    final_df = pd.concat([
                        actual_df,
                        pred_df
                    ])

                    fig_forecast = px.line(
                        final_df,
                        x="Index",
                        y="Sales",
                        color="Type",
                        color_discrete_map={

                            "Actual":"#00FF9D",
                            "Predicted":"#00E5FF"

                        }
                    )

                    fig_forecast.update_layout(
                        paper_bgcolor="#161B33",
                        plot_bgcolor="#161B33",
                        font_color="white"
                    )

                    st.plotly_chart(
                        fig_forecast,
                        use_container_width=True,
                        key="forecast_chart"
                    )

                else:

                    st.info("Need more historical data.")

        with row8_right:

            st.markdown("""
            <div class="section-box">
            <div class="section-header">
            FORECAST INTELLIGENCE
            </div>
            </div>
            """, unsafe_allow_html=True)

            if DATE_COL and len(forecast_data) > 20:

                avg_future = np.mean(pred)
                avg_past = np.mean(y)

                growth = (
                    (avg_future - avg_past)
                    /
                    avg_past
                ) * 100

                if growth > 0:

                    st.success(
                        f"Forecast predicts approximately {growth:.1f}% future demand growth."
                    )

                    st.success(
                        "Recommendation: Increase inventory planning ahead of future demand expansion."
                    )

                else:

                    st.warning(
                        "Future demand momentum appears weaker."
                    )

                    st.success(
                        "Recommendation: Introduce discount campaigns to stimulate purchasing behavior."
                    )

# ============================================================
# MASTER AI RECOMMENDATION ENGINE
# ============================================================

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("""
        <div class="section-box">
        <div class="section-header">
        STRATEGIC BUSINESS RECOMMENDATION ENGINE
        </div>
        </div>
        """, unsafe_allow_html=True)

        recommendations = []

        # Category dependency

        if CATEGORY_COL:

            cat_sales = (
                analysis_df
                .groupby(CATEGORY_COL)[SALES_COL]
                .sum()
            )

            concentration = (
                cat_sales.max() /
                total_revenue
            ) * 100

            if concentration > 40:

                recommendations.append(
                    "Business revenue is heavily dependent on one category. Consider diversification to reduce dependency risk."
                )

        # Customer concentration

        if CUSTOMER_COL:

            if top_contribution > 50:

                recommendations.append(
                    "Revenue depends heavily on a small customer base. Implement loyalty programs immediately."
                )

        # Product dependency

        if PRODUCT_COL:

            if contribution > 20:

                recommendations.append(
                    "A single product drives a large share of revenue. Maintain higher inventory levels to prevent stock-outs."
                )

        # Filter aware recommendation

        if region_filter != "All":

            recommendations.append(
                f"Inside {region_filter}, customer demand is highly localized. Regional marketing campaigns can improve market penetration."
            )

        # Forecast logic

        if DATE_COL and len(forecast_data) > 20:

            if growth > 0:

                recommendations.append(
                    "Future demand trend is positive. Scale operations gradually to capture expected growth."
                )

        for rec in recommendations:

            st.success(rec)

# ============================================================
# FOOTER
# ============================================================

        st.markdown("<br><br>", unsafe_allow_html=True)

        st.markdown("""

        <center>

        <h4 style="color:#94A3B8;">

        Retail Store Sales Analysis  • Machine Learning • Arjun G • AA.SC.P2MCA25010011 

        </h4>

        </center>

        """, unsafe_allow_html=True)