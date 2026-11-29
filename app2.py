import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# -----------------------------
# Page Setup & Styling
# -----------------------------
st.set_page_config(
    page_title="Smart House Valuation Dashboard",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .dashboard-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        color: #f8fafc;
        margin-bottom: 1.2rem;
        border: 1px solid rgba(148, 163, 184, 0.2);
    }
    .dashboard-header h1 {
        margin: 0;
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .dashboard-header p {
        margin: 0.35rem 0 0 0;
        color: #cbd5e1;
        font-size: 0.95rem;
    }
    .kpi-card {
        background: rgba(30, 41, 59, 0.04);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 12px;
        padding: 1rem 1.2rem;
    }
    .valuation-banner {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.12), rgba(37, 99, 235, 0.08));
        border: 1px solid rgba(16, 185, 129, 0.35);
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
    }
    .valuation-label {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        opacity: 0.8;
        margin-bottom: 0.25rem;
    }
    .valuation-price {
        font-size: 2.2rem;
        font-weight: 800;
        color: #10b981;
        margin: 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------
# Cached Loaders
# -----------------------------
@st.cache_resource
def load_model():
    return joblib.load("house_price_model.pkl")


@st.cache_data
def load_dataset():
    df = pd.read_csv("train.csv")
    numeric_cols = df.select_dtypes(include="number").columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
    cat_cols = df.select_dtypes(exclude="number").columns
    df[cat_cols] = df[cat_cols].fillna("Unknown")
    return df


@st.cache_data
def load_metrics():
    metrics_path = Path("model_metrics.json")
    if metrics_path.exists():
        with open(metrics_path, encoding="utf-8") as f:
            return json.load(f)
    return None


model = load_model()
df = load_dataset()
metrics_data = load_metrics()

best_rmse = metrics_data["best_metrics"]["rmse"] if metrics_data else 27250.46
best_mae = metrics_data["best_metrics"]["mae"] if metrics_data else 17313.74
best_r2 = metrics_data["best_metrics"]["r2"] if metrics_data else 0.9032

# -----------------------------
# Sidebar - Property Controls
# -----------------------------
st.sidebar.header("🏡 Property Specifications")
st.sidebar.caption("Adjust features below for real-time valuation.")

with st.sidebar.expander("📐 Size & Structure", expanded=True):
    overall_qual = st.slider("Overall Quality (1–10)", 1, 10, 6)
    gr_liv_area = st.number_input("Ground Living Area (sq ft)", min_value=300, max_value=6000, value=1600, step=50)
    total_bsmt = st.number_input("Total Basement Area (sq ft)", min_value=0, max_value=4000, value=900, step=50)
    first_floor = st.number_input("1st Floor Area (sq ft)", min_value=300, max_value=4000, value=1200, step=50)
    garage_cars = st.slider("Garage Capacity (cars)", 0, 5, 2)
    garage_area = st.number_input("Garage Area (sq ft)", min_value=0, max_value=1500, value=480, step=20)

with st.sidebar.expander("📍 Location & Style", expanded=True):
    neighborhoods = sorted(df["Neighborhood"].unique().tolist())
    default_nb = neighborhoods.index("CollgCr") if "CollgCr" in neighborhoods else 0
    neighborhood = st.selectbox("Neighborhood", neighborhoods, index=default_nb)
    mszoning = st.selectbox("MS Zoning", ["RL", "RM", "FV", "RH", "C (all)"])
    street = st.selectbox("Street", ["Pave", "Grvl"])
    house_style = st.selectbox(
        "House Style",
        ["1Story", "2Story", "1.5Fin", "1.5Unf", "SLvl", "SFoyer", "2.5Fin", "2.5Unf"],
    )
    sale_condition = st.selectbox(
        "Sale Condition",
        ["Normal", "Partial", "Family", "Abnorml", "Alloca", "AdjLand"],
    )

with st.sidebar.expander("✨ Quality & Amenities", expanded=True):
    quality_options = ["Ex", "Gd", "TA", "Fa", "Po", "Unknown"]
    exter_qual = st.selectbox("Exterior Quality", quality_options, index=1)
    bsmt_qual = st.selectbox("Basement Quality", quality_options, index=1)
    kitchen_qual = st.selectbox("Kitchen Quality", quality_options, index=1)
    garage_qual = st.selectbox("Garage Quality", quality_options, index=2)
    central_air = st.selectbox("Central Air", ["Y", "N"])

# -----------------------------
# Build Input & Predict
# -----------------------------
input_df = pd.DataFrame(
    {
        "OverallQual": [overall_qual],
        "GrLivArea": [gr_liv_area],
        "GarageCars": [garage_cars],
        "GarageArea": [garage_area],
        "TotalBsmtSF": [total_bsmt],
        "1stFlrSF": [first_floor],
        "MSZoning": [mszoning],
        "Street": [street],
        "Neighborhood": [neighborhood],
        "HouseStyle": [house_style],
        "ExterQual": [exter_qual],
        "BsmtQual": [bsmt_qual],
        "CentralAir": [central_air],
        "KitchenQual": [kitchen_qual],
        "GarageQual": [garage_qual],
        "SaleCondition": [sale_condition],
    }
)

predicted_price = float(model.predict(input_df)[0])
median_market_price = float(df["SalePrice"].median())
price_diff_pct = ((predicted_price - median_market_price) / median_market_price) * 100
price_per_sqft = predicted_price / max(gr_liv_area, 1)

# -----------------------------
# Header & Top KPI Strip
# -----------------------------
st.markdown(
    """
    <div class="dashboard-header">
        <h1>🏠 Smart House Price Valuation Dashboard</h1>
        <p>Gradient Boosted Valuation (XGBoost Regressor) • 16 Selected Features • Ames Housing Market Analytics</p>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "Estimated Market Value",
    f"${predicted_price:,.0f}",
    f"{price_diff_pct:+.1f}% vs market median",
)
k2.metric(
    "Price per Sq Ft",
    f"${price_per_sqft:,.0f}/sq ft",
    f"{gr_liv_area:,} sq ft living area",
)
k3.metric(
    "Model R² Score (XGBoost)",
    f"{best_r2 * 100:.2f}%",
    "+6.24% vs Linear Regression",
)
k4.metric(
    "Model RMSE",
    f"${best_rmse:,.0f}",
    f"MAE: ${best_mae:,.0f}",
)

st.write("")

# -----------------------------
# Dashboard Tabs
# -----------------------------
tab1, tab2, tab3 = st.tabs(
    ["🎯 Valuation & Comparables", "📊 EDA & Market Insights", "🧠 Model & Feature Importance"]
)

with tab1:
    left_col, right_col = st.columns([1.05, 1.35], gap="large")

    with left_col:
        low_est = max(0, predicted_price - best_rmse)
        high_est = predicted_price + best_rmse
        st.markdown(
            f"""
            <div class="valuation-banner">
                <div class="valuation-label">Predicted Property Valuation</div>
                <div class="valuation-price">${predicted_price:,.2f}</div>
                <p style="margin: 0.45rem 0 0 0; font-size: 0.9rem; opacity: 0.85;">
                    Expected Error Band (±1 RMSE): <strong>${low_est:,.0f} – ${high_est:,.0f}</strong>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.subheader("Selected Property Profile")
        profile_df = pd.DataFrame(
            {
                "Feature": [
                    "Overall Quality",
                    "Ground Living Area",
                    "Total Basement",
                    "1st Floor Area",
                    "Garage",
                    "Neighborhood / Zoning",
                    "Style / Central Air",
                    "Quality (Ext / Bsmt / Kit / Gar)",
                ],
                "Value": [
                    f"{overall_qual} / 10",
                    f"{gr_liv_area:,} sq ft",
                    f"{total_bsmt:,} sq ft",
                    f"{first_floor:,} sq ft",
                    f"{garage_cars} cars ({garage_area:,} sq ft)",
                    f"{neighborhood} ({mszoning})",
                    f"{house_style} • AC: {central_air}",
                    f"{exter_qual} / {bsmt_qual} / {kitchen_qual} / {garage_qual}",
                ],
            }
        )
        st.dataframe(profile_df, use_container_width=True, hide_index=True)

    with right_col:
        st.subheader("Market Price Position")
        fig_pos = px.histogram(
            df,
            x="SalePrice",
            nbins=40,
            color_discrete_sequence=["#3b82f6"],
            opacity=0.75,
            labels={"SalePrice": "Sale Price ($)"},
        )
        fig_pos.add_vline(
            x=predicted_price,
            line_width=3,
            line_dash="solid",
            line_color="#10b981",
            annotation_text=f"Your Estimate: ${predicted_price:,.0f}",
            annotation_position="top right",
        )
        fig_pos.add_vline(
            x=median_market_price,
            line_width=2,
            line_dash="dash",
            line_color="#f59e0b",
            annotation_text=f"Market Median: ${median_market_price:,.0f}",
            annotation_position="top left",
        )
        fig_pos.update_layout(
            height=380,
            margin=dict(l=10, r=10, t=30, b=10),
            yaxis_title="Number of Homes",
            showlegend=False,
        )
        st.plotly_chart(fig_pos, use_container_width=True)

    st.subheader(f"Comparable Homes in {neighborhood}")
    comps = df[df["Neighborhood"] == neighborhood].copy()
    if comps.empty:
        comps = df.copy()
    comps["AreaDiff"] = (comps["GrLivArea"] - gr_liv_area).abs()
    comps_display = (
        comps.sort_values("AreaDiff")
        .head(5)[
            [
                "Neighborhood",
                "OverallQual",
                "GrLivArea",
                "TotalBsmtSF",
                "GarageCars",
                "ExterQual",
                "KitchenQual",
                "SalePrice",
            ]
        ]
        .reset_index(drop=True)
    )
    st.dataframe(
        comps_display.style.format({"SalePrice": "${:,.0f}", "GrLivArea": "{:,}", "TotalBsmtSF": "{:,}"}),
        use_container_width=True,
        hide_index=True,
    )

with tab2:
    st.subheader("Exploratory Data Analysis & Market Drivers")
    c1, c2 = st.columns(2, gap="large")

    with c1:
        fig_scatter = px.scatter(
            df,
            x="GrLivArea",
            y="SalePrice",
            color="OverallQual",
            color_continuous_scale="Viridis",
            opacity=0.7,
            title="Living Area vs. Sale Price (Colored by Overall Quality)",
            labels={"GrLivArea": "Ground Living Area (sq ft)", "SalePrice": "Sale Price ($)"},
        )
        fig_scatter.update_layout(height=400, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_scatter, use_container_width=True)

    with c2:
        nb_median = (
            df.groupby("Neighborhood")["SalePrice"]
            .median()
            .sort_values(ascending=True)
            .reset_index()
        )
        fig_nb = px.bar(
            nb_median,
            x="SalePrice",
            y="Neighborhood",
            orientation="h",
            color="SalePrice",
            color_continuous_scale="Blues",
            title="Median Sale Price by Neighborhood",
            labels={"SalePrice": "Median Sale Price ($)", "Neighborhood": ""},
        )
        fig_nb.update_layout(height=400, margin=dict(l=10, r=10, t=40, b=10), coloraxis_showscale=False)
        st.plotly_chart(fig_nb, use_container_width=True)

    c3, c4 = st.columns(2, gap="large")
    with c3:
        fig_qual = px.box(
            df,
            x="KitchenQual",
            y="SalePrice",
            category_orders={"KitchenQual": ["Ex", "Gd", "TA", "Fa", "Po"]},
            color="KitchenQual",
            title="Sale Price Distribution by Kitchen Quality",
            labels={"SalePrice": "Sale Price ($)", "KitchenQual": "Kitchen Quality"},
        )
        fig_qual.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10), showlegend=False)
        st.plotly_chart(fig_qual, use_container_width=True)

    with c4:
        fig_log = px.histogram(
            np.log1p(df["SalePrice"]),
            nbins=35,
            color_discrete_sequence=["#10b981"],
            title=f"Log-Transformed SalePrice (Skew: {np.log1p(df['SalePrice']).skew():.2f} vs Raw {df['SalePrice'].skew():.2f})",
            labels={"value": "log1p(SalePrice)"},
        )
        fig_log.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10), showlegend=False, yaxis_title="Count")
        st.plotly_chart(fig_log, use_container_width=True)

with tab3:
    st.subheader("Pipeline Progression: Linear Regression → XGBoost")

    if metrics_data:
        comp_df = pd.DataFrame(metrics_data["models"])
        st.dataframe(
            comp_df.style.format(
                {
                    "MAE": "${:,.2f}",
                    "MSE": "{:,.0f}",
                    "RMSE": "${:,.2f}",
                    "R2 Score": "{:.4f}",
                    "Variance Explained (%)": "{:.2f}%",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        m1, m2 = st.columns(2, gap="large")
        with m1:
            fig_rmse = px.bar(
                comp_df,
                x="Model",
                y="RMSE",
                color="Model",
                text_auto=".0f",
                title="RMSE Comparison (Lower is Better)",
                color_discrete_sequence=["#f59e0b", "#3b82f6", "#10b981"],
            )
            fig_rmse.update_layout(height=380, showlegend=False, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_rmse, use_container_width=True)

        with m2:
            fi_df = pd.DataFrame(metrics_data["top_feature_importances"]).copy()
            fi_df["CleanFeature"] = (
                fi_df["Feature"]
                .str.replace("numeric__", "", regex=False)
                .str.replace("ordinal__", "", regex=False)
                .str.replace("nominal__", "", regex=False)
            )
            fi_df = fi_df.sort_values("Importance", ascending=True)
            fig_fi = px.bar(
                fi_df,
                x="Importance",
                y="CleanFeature",
                orientation="h",
                color="Importance",
                color_continuous_scale="Tealgrn",
                title="Top 15 Feature Importances (XGBoost Tuned)",
                labels={"CleanFeature": "Feature", "Importance": "Gain Importance"},
            )
            fig_fi.update_layout(height=380, coloraxis_showscale=False, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_fi, use_container_width=True)
    else:
        st.info("Run `house_price_predictions.ipynb` to generate `model_metrics.json` for full model diagnostics.")
