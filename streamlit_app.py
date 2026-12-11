import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    RandomForestClassifier,
    GradientBoostingClassifier,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_recall_fscore_support,
    roc_curve,
    auc,
    confusion_matrix,
)

# -----------------------------------------------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Palays & Corns | Grain Stocks Analytics",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.3rem;
        font-weight: 700;
        color: #1E5631;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #555555;
        margin-bottom: 1.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# DATA LOADING & CLEANING
# -----------------------------------------------------------------------------
@st.cache_data
def load_data():
    local_csv = "Rice and Corn- Monthly Total Stocks Inventory by Sector (1).csv"
    raw_url = (
        "https://raw.githubusercontent.com/jenevievesumayang49-afk/"
        "Palays-And-Corns/main/Rice%20and%20Corn-%20Monthly%20Total%20"
        "Stocks%20Inventory%20by%20Sector%20(1).csv"
    )
    if os.path.exists(local_csv):
        df_raw = pd.read_csv(local_csv, skiprows=1)
    else:
        df_raw = pd.read_csv(raw_url, skiprows=1)

    df_raw.columns = df_raw.columns.str.strip()

    df_clean = df_raw.dropna(subset=["Sector", "Year"]).copy()
    df_clean["Sector"] = df_clean["Sector"].str.strip()
    df_clean["Year"] = df_clean["Year"].astype(int)

    months = [
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December"
    ]
    for m in months:
        df_clean[m] = pd.to_numeric(df_clean[m], errors="coerce")

    df_clean["Average_Stock"] = df_clean[months].mean(axis=1)
    return df_clean, months


# -----------------------------------------------------------------------------
# MODEL TRAINING
# -----------------------------------------------------------------------------
@st.cache_resource
def train_models(df_clean):
    predict_df = df_clean.dropna(subset=["Sector", "Year", "Average_Stock"]).copy()
    X = predict_df[["Year", "Sector"]]
    y_reg = predict_df["Average_Stock"]

    median_stock = predict_df["Average_Stock"].median()
    y_clf = (predict_df["Average_Stock"] > median_stock).astype(int)

    preprocessor = ColumnTransformer(
        transformers=[("cat", OneHotEncoder(handle_unknown="ignore"), ["Sector"])],
        remainder="passthrough",
    )

    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
        X, y_reg, test_size=0.2, random_state=42
    )

    reg_models = {
        "Random Forest": RandomForestRegressor(random_state=42, n_estimators=100),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
        "Linear Regression": LinearRegression(),
    }

    reg_results = {}
    trained_reg_pipelines = {}

    for name, model in reg_models.items():
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
        pipe.fit(X_train_r, y_train_r)
        y_pred = pipe.predict(X_test_r)

        reg_results[name] = {
            "MAE": mean_absolute_error(y_test_r, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y_test_r, y_pred)),
            "R² Score": r2_score(y_test_r, y_pred),
        }
        trained_reg_pipelines[name] = pipe

    reg_df = pd.DataFrame(reg_results).T.sort_values(by="R² Score", ascending=False)

    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
        X, y_clf, test_size=0.2, random_state=42
    )

    clf_models = {
        "Random Forest": RandomForestClassifier(random_state=42, n_estimators=100),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
        "Naive Bayes": GaussianNB(),
    }

    clf_results = {}
    trained_clf_pipelines = {}
    roc_data = {}
    cm_data = {}

    for name, model in clf_models.items():
        if name == "Naive Bayes":
            pipe = Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    (
                        "to_dense",
                        FunctionTransformer(
                            lambda x: x.toarray() if hasattr(x, "toarray") else x,
                            accept_sparse=True,
                        ),
                    ),
                    ("classifier", model),
                ]
            )
        else:
            pipe = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", model)])

        pipe.fit(X_train_c, y_train_c)
        y_pred = pipe.predict(X_test_c)
        y_probs = pipe.predict_proba(X_test_c)[:, 1]

        acc = accuracy_score(y_test_c, y_pred)
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_test_c, y_pred, average="binary"
        )
        fpr, tpr, _ = roc_curve(y_test_c, y_probs)
        roc_auc = auc(fpr, tpr)

        clf_results[name] = {
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-Score": f1,
            "ROC-AUC": roc_auc,
        }
        trained_clf_pipelines[name] = pipe
        roc_data[name] = (fpr, tpr, roc_auc)
        cm_data[name] = confusion_matrix(y_test_c, y_pred)

    clf_df = pd.DataFrame(clf_results).T.sort_values(by="F1-Score", ascending=False)

    return (
        reg_df,
        trained_reg_pipelines,
        clf_df,
        trained_clf_pipelines,
        roc_data,
        cm_data,
        median_stock,
    )


# -----------------------------------------------------------------------------
# MAIN APPLICATION UI
# -----------------------------------------------------------------------------
try:
    df_clean, months = load_data()
    (
        reg_df,
        reg_pipelines,
        clf_df,
        clf_pipelines,
        roc_data,
        cm_data,
        median_stock,
    ) = train_models(df_clean)
except Exception as e:
    st.error(f"Error loading dataset: {e}")
    st.stop()

st.sidebar.title("🌾 Palays & Corns")
st.sidebar.markdown(
    "Monthly Total Stocks Inventory Analytics by Sector (1980 – 2026)"
)
st.sidebar.divider()

all_sectors = sorted(df_clean["Sector"].unique())
selected_sectors = st.sidebar.multiselect(
    "Filter Sectors (Descriptive View)",
    options=all_sectors,
    default=all_sectors,
)

year_min, year_max = int(df_clean["Year"].min()), int(df_clean["Year"].max())
selected_years = st.sidebar.slider(
    "Select Year Range",
    min_value=year_min,
    max_value=year_max,
    value=(year_min, year_max),
)

st.sidebar.divider()
st.sidebar.caption(
    "Source: [GitHub Repository](https://github.com/jenevievesumayang49-afk/Palays-And-Corns)"
)

filtered_df = df_clean[
    (df_clean["Sector"].isin(selected_sectors))
    & (df_clean["Year"] >= selected_years[0])
    & (df_clean["Year"] <= selected_years[1])
]

st.markdown(
    '<div class="main-header">🌾 Palays & Corns Inventory Analytics</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-header">Descriptive & Predictive Machine Learning Dashboard for Monthly Rice and Corn Stocks by Sector</div>',
    unsafe_allow_html=True,
)

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
with kpi1:
    st.metric("Total Records", f"{len(filtered_df):,}")
with kpi2:
    st.metric("Years Covered", f"{selected_years[0]} – {selected_years[1]}")
with kpi3:
    st.metric(
        "Avg Monthly Stock",
        f"{filtered_df['Average_Stock'].mean():,.0f}" if not filtered_df.empty else "0",
    )
with kpi4:
    st.metric("Best ML Model (R²)", f"{reg_df.index[0]} ({reg_df['R² Score'].iloc[0]:.3f})")

st.write("")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "📊 Descriptive Analytics",
        "📈 Regression Models",
        "🎯 Classification Models",
        "🔮 Interactive Predictor",
        "🗂️ Raw Dataset",
    ]
)

with tab1:
    if filtered_df.empty:
        st.warning("No data matches your current sidebar filters. Please adjust them.")
    else:
        st.subheader("1. Average Monthly Stocks Inventory by Year and Sector")
        fig_bar = px.bar(
            filtered_df,
            x="Year",
            y="Average_Stock",
            color="Sector",
            barmode="group",
            labels={"Average_Stock": "Average Stock Level", "Year": "Year"},
            height=450,
        )
        fig_bar.update_layout(xaxis_tickangle=-45, legend_title="Sector")
        st.plotly_chart(fig_bar, use_container_width=True)

        col_left, col_right = st.columns(2)

        with col_left:
            st.subheader("2. Stock Share Breakdown (Sub-Sectors)")
            sub_sectors = filtered_df[
                filtered_df["Sector"].str.contains(
                    "Household|Commercial|NFA", case=False, na=False
                )
            ]
            if not sub_sectors.empty:
                sector_shares = (
                    sub_sectors.groupby("Sector")["Average_Stock"].sum().reset_index()
                )
                fig_pie = px.pie(
                    sector_shares,
                    values="Average_Stock",
                    names="Sector",
                    hole=0.35,
                    color_discrete_sequence=px.colors.qualitative.Pastel,
                )
                fig_pie.update_traces(textposition="inside", textinfo="percent+label")
                st.plotly_chart(fig_pie, use_container_width=True)
            else:
                st.info("Select Household, Commercial, or NFA sectors to view share breakdown.")

        with col_right:
            st.subheader("3. Seasonality: January vs. July Stocks")
            if not sub_sectors.empty:
                fig_season = px.scatter(
                    sub_sectors,
                    x="January",
                    y="July",
                    color="Sector",
                    size="Year",
                    hover_data=["Year"],
                    labels={
                        "January": "January Stock Level",
                        "July": "July Stock Level",
                    },
                )
                st.plotly_chart(fig_season, use_container_width=True)
            else:
                st.info("Select sub-sectors to compare January vs. July seasonality.")

        st.subheader("4. Historical Inventory Trends Over Time")
        fig_trend = px.scatter(
            filtered_df,
            x="Year",
            y="Average_Stock",
            color="Sector",
            trendline="lowess",
            labels={"Average_Stock": "Average Stock Level"},
            height=420,
        )
        st.plotly_chart(fig_trend, use_container_width=True)

with tab2:
    st.subheader("Continuous Stock Level Prediction (4 Regression Algorithms)")
    st.markdown(
        "Models trained on **Year** and **Sector** to predict continuous **Average Monthly Stock** levels."
    )

    col_r1, col_r2 = st.columns([1.1, 1])

    with col_r1:
        st.markdown("#### Performance Metrics Comparison")
        st.dataframe(
            reg_df.style.format(
                {"MAE": "{:,.2f}", "RMSE": "{:,.2f}", "R² Score": "{:.4f}"}
            ).highlight_max(subset=["R² Score"], color="#d4edda"),
            use_container_width=True,
        )
        st.success(
            f"**Top Performing Regressor:** **{reg_df.index[0]}** achieved the highest R² Score of **{reg_df['R² Score'].iloc[0]:.4f}** and lowest MAE of **{reg_df['MAE'].iloc[0]:,.2f}**."
        )

    with col_r2:
        st.markdown("#### R² Score Comparison (Higher is Better)")
        fig_r2 = px.bar(
            reg_df.reset_index(),
            x="index",
            y="R² Score",
            color="index",
            text_auto=".4f",
            labels={"index": "Algorithm", "R² Score": "R² Score"},
            color_discrete_sequence=px.colors.sequential.Viridis,
        )
        fig_r2.update_layout(yaxis_range=[0, 1.1], showlegend=False)
        st.plotly_chart(fig_r2, use_container_width=True)

with tab3:
    st.subheader("Binary Stock Level Classification (High vs. Low Stock)")
    st.markdown(
        f"Records are classified into **High Stock (Class 1)** if Average Stock > Median (**{median_stock:,.2f}**) or **Low Stock (Class 0)** otherwise."
    )

    st.markdown("#### 5-Algorithm Performance Summary")
    st.dataframe(
        clf_df.style.format("{:.4f}").highlight_max(
            subset=["Accuracy", "F1-Score", "ROC-AUC"], color="#d4edda"
        ),
        use_container_width=True,
    )

    col_c1, col_c2 = st.columns(2)

    with col_c1:
        st.markdown("#### Receiver Operating Characteristic (ROC) Curves")
        fig_roc = go.Figure()
        for name, (fpr, tpr, roc_auc) in roc_data.items():
            fig_roc.add_trace(
                go.Scatter(
                    x=fpr,
                    y=tpr,
                    mode="lines",
                    name=f"{name} (AUC = {roc_auc:.3f})",
                )
            )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                line=dict(dash="dash", color="gray"),
                name="Random Guess (AUC = 0.500)",
            )
        )
        fig_roc.update_layout(
            xaxis_title="False Positive Rate (FPR)",
            yaxis_title="True Positive Rate (TPR)",
            height=450,
            legend=dict(x=0.45, y=0.05),
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    with col_c2:
        st.markdown("#### Confusion Matrix Inspector")
        selected_clf = st.selectbox(
            "Select Classification Algorithm", options=list(cm_data.keys())
        )
        cm = cm_data[selected_clf]
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            color_continuous_scale="Blues",
            x=["Predicted Low", "Predicted High"],
            y=["Actual Low", "Actual High"],
            labels=dict(x="Predicted Label", y="True Label", color="Count"),
        )
        fig_cm.update_layout(height=380)
        st.plotly_chart(fig_cm, use_container_width=True)

with tab4:
    st.subheader("🔮 Predict Grain Stock Inventory")
    st.markdown(
        "Choose a **Sector**, **Target Year**, and **Machine Learning Algorithm** to forecast stock inventory levels."
    )

    p_col1, p_col2, p_col3 = st.columns(3)
    with p_col1:
        input_sector = st.selectbox("Select Sector", options=all_sectors)
    with p_col2:
        input_year = st.number_input(
            "Enter Year", min_value=1980, max_value=2050, value=2026, step=1
        )
    with p_col3:
        input_model_name = st.selectbox(
            "Select Regression Model", options=list(reg_pipelines.keys())
        )

    if st.button("Run Prediction", type="primary"):
        input_df = pd.DataFrame({"Year": [input_year], "Sector": [input_sector]})
        pred_stock = reg_pipelines[input_model_name].predict(input_df)[0]

        clf_key = (
            input_model_name
            if input_model_name in clf_pipelines
            else "Random Forest"
        )
        pred_class = clf_pipelines[clf_key].predict(input_df)[0]
        pred_prob = clf_pipelines[clf_key].predict_proba(input_df)[0][1]

        res1, res2 = st.columns(2)
        with res1:
            st.metric(
                label=f"Predicted Average Monthly Stock ({input_model_name})",
                value=f"{pred_stock:,.2f} Metric Tons",
            )
        with res2:
            status_label = (
                "HIGH STOCK (Above Median)"
                if pred_class == 1
                else "LOW STOCK (Below Median)"
            )
            st.metric(
                label=f"Stock Level Classification ({clf_key})",
                value=status_label,
                delta=f"{pred_prob * 100:.1f}% High Stock Probability",
            )

with tab5:
    st.subheader("Cleaned Dataset Preview")
    st.dataframe(filtered_df, use_container_width=True)

    csv_download = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Download Filtered Dataset as CSV",
        data=csv_download,
        file_name="palays_and_corns_filtered.csv",
        mime="text/csv",
    )
