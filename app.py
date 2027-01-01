from pathlib import Path
from datetime import date

import streamlit as st
import pandas as pd
import joblib

# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "demand_model.pkl"

st.set_page_config(
    page_title="DemandCast | AI Forecasting",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# PREMIUM DESIGN
# ==========================================

st.markdown("""
<style>
.stApp {
    background: #F3F6FC;
    color: #172B4D;
}

.main .block-container {
    max-width: 1400px;
    padding: 2rem 3rem;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #07152E, #123D78);
}

[data-testid="stSidebar"] * {
    color: white !important;
}

[data-testid="stSidebar"] h1 {
    font-size: 29px;
    font-weight: 850;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 12px;
    border-radius: 10px;
    font-weight: 650;
}

/* Header */
.hero {
    background: linear-gradient(120deg, #102A56, #2457C5, #7048E8);
    padding: 35px;
    border-radius: 20px;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 8px 25px rgba(37, 87, 197, 0.18);
}

.hero h1 {
    color: white !important;
    font-size: 36px;
    margin: 0;
}

.hero p {
    color: #E4ECFF !important;
    font-size: 16px;
    margin-bottom: 0;
}

/* Section headings */
.section-title {
    color: #102A56;
    font-size: 25px;
    font-weight: 800;
    margin: 28px 0 18px 0;
}

/* Custom dashboard cards */
.info-card {
    background: white;
    border-radius: 17px;
    padding: 23px;
    border: 1px solid #DFE8F7;
    box-shadow: 0 5px 18px rgba(16,42,86,0.06);
    min-height: 145px;
}

.info-card .icon {
    font-size: 28px;
}

.info-card .label {
    color: #64748B;
    font-size: 14px;
    font-weight: 650;
    margin-top: 12px;
}

.info-card .value {
    color: #2457C5;
    font-size: 25px;
    font-weight: 850;
    margin-top: 5px;
}

/* Welcome and summary */
.welcome-card {
    background: white;
    padding: 28px;
    border-radius: 18px;
    border: 1px solid #DFE8F7;
    box-shadow: 0 5px 18px rgba(16,42,86,0.05);
    margin-top: 20px;
}

.welcome-card h2 {
    color: #102A56 !important;
}

.welcome-card p {
    color: #64748B;
    line-height: 1.8;
}

/* Prediction form */
[data-testid="stForm"] {
    background: white;
    padding: 28px;
    border-radius: 18px;
    border: 1px solid #DFE8F7;
    box-shadow: 0 6px 20px rgba(16,42,86,0.06);
}

/* Buttons */
.stButton button,
.stFormSubmitButton button {
    background: linear-gradient(90deg, #2563EB, #7048E8) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    min-height: 48px;
    font-weight: 750 !important;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    background: #1746B0 !important;
}

/* Result card */
.result-card {
    background: linear-gradient(120deg, #E7F8EF, #DDF3FF);
    border: 1px solid #A7E5C1;
    border-left: 6px solid #16A36A;
    padding: 25px;
    border-radius: 17px;
    margin: 20px 0;
}

.result-card h2 {
    color: #087443 !important;
    font-size: 29px;
}

.result-card p {
    color: #24543D;
    font-size: 16px;
}

/* Metrics */
[data-testid="stMetric"] {
    background: white;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #DFE8F7;
    box-shadow: 0 4px 15px rgba(16,42,86,0.05);
}

[data-testid="stMetricValue"] {
    color: #2457C5 !important;
    font-weight: 800;
}

/* Footer */
.footer {
    text-align: center;
    color: #64748B;
    padding: 25px;
    font-size: 14px;
}

hr {
    border-color: #DFE8F7 !important;
}
/* Clear and visible prediction input fields */

.stApp label,
.stApp [data-testid="stWidgetLabel"] p {
    color: #102A56 !important;
    font-weight: 700 !important;
    opacity: 1 !important;
}

/* Product dropdown */
div[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    border: 1px solid #94A3B8 !important;
    border-radius: 10px !important;
}

div[data-baseweb="select"] * {
    color: #102A56 !important;
    opacity: 1 !important;
}

/* Price and date fields */
.stNumberInput input,
.stDateInput input {
    background-color: #FFFFFF !important;
    color: #102A56 !important;
    border: 1px solid #94A3B8 !important;
    font-weight: 600 !important;
    opacity: 1 !important;
}

/* Placeholder text */
.stApp input::placeholder {
    color: #64748B !important;
    opacity: 1 !important;
}

/* Input focus */
.stNumberInput input:focus,
.stDateInput input:focus {
    border: 2px solid #2563EB !important;
}
</style>
""", unsafe_allow_html=True)

# Prediction History
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model_available = MODEL_PATH.exists()


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("📊 DemandCast")
st.sidebar.caption("AI Demand Forecasting Platform")
st.sidebar.markdown("---")
st.sidebar.markdown("### MAIN MENU")

page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Demand Prediction","Prediction History","Forecast Analytics","Product Insights","About"],
    label_visibility="collapsed"
)

st.sidebar.markdown("---")

st.sidebar.markdown("""
<div style="text-align:center; padding-top:70px;">
    <div style="font-size:45px;">📈</div>
    <h3>Smarter Forecast.</h3>
    <p>Greater Growth.</p>
</div>
""", unsafe_allow_html=True)

if model_available:
    st.sidebar.success("Forecasting Model Ready")
else:
    st.sidebar.error("Model File Not Found")


# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <h1>📊 Welcome to DemandCast</h1>
        <p>AI-Powered Sales & Demand Forecasting System</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Business Overview</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="info-card">
            <div class="icon">🤖</div>
            <div class="label">Forecasting Model</div>
            <div class="value">Ready</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
            <div class="icon">📦</div>
            <div class="label">Supported Products</div>
            <div class="value">03 Products</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="info-card">
            <div class="icon">⚡</div>
            <div class="label">Prediction Engine</div>
            <div class="value">Active</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="welcome-card">
        <h2>🏠 Your Smart Business Forecasting Assistant</h2>
        <p>
        DemandCast helps estimate future product demand using
        a trained machine-learning model. Enter your product
        information and forecast date to generate a prediction.
        </p>
    </div>
    """, unsafe_allow_html=True)

    if model_available:
        st.success("✓ Your trained forecasting model is connected.")
    else:
        st.error("Model not found. Check outputs/demand_model.pkl.")

    st.markdown(
        '<div class="section-title">Explore DemandCast</div>',
        unsafe_allow_html=True
    )

    a, b = st.columns(2)

    with a:
        st.info("📈 Demand Prediction\n\nGenerate product demand forecasts.")

    with b:
        st.info("ℹ️ About\n\nLearn about the project and technologies.")


# ==========================================
# DEMAND PREDICTION
# ==========================================

elif page == "Demand Prediction":

    st.markdown("""
    <div class="hero">
        <h1>📈 Demand Prediction</h1>
        <p>Generate intelligent product demand forecasts</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Enter Product Information</div>',
        unsafe_allow_html=True
    )

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            product = st.selectbox(
                "📦 Select Product",
                ["Laptop", "Headphones", "Mobile"]
            )

            price = st.number_input(
                "💰 Product Price (₹)",
                min_value=1.0,
                value=1000.0,
                step=100.0
            )

        with col2:
            selected_date = st.date_input(
                "📅 Forecast Date",
                value=date.today()
            )

            st.write("")
            st.caption("Choose the date for your demand forecast.")

        submit = st.form_submit_button(
            "🚀 Generate Demand Forecast",
            use_container_width=True
        )

    if submit:

        if not model_available:
            st.error(
                "Model file not found. Check outputs/demand_model.pkl."
            )

        else:
            try:
                model = load_model()

                input_data = pd.DataFrame([{
                    "Product": product,
                    "Price": price,
                    "Day": selected_date.day,
                    "Month": selected_date.month,
                    "DayOfWeek": selected_date.weekday()
                }])

                prediction = float(model.predict(input_data)[0])
                st.session_state.prediction_history.append({
                     "Product": product,
                     "Price (₹)": price,
                     "Forecast Date": str(selected_date),
                     "Predicted Demand": round(prediction, 2)
})

                st.markdown(
                    '<div class="section-title">Your Forecast Result</div>',
                    unsafe_allow_html=True
                )

                st.markdown(f"""
                <div class="result-card">
                    <p>✓ DEMAND FORECAST GENERATED SUCCESSFULLY</p>
                    <h2>{prediction:.2f} Units</h2>
                    <p>Predicted demand for {product}</p>
                </div>
                """, unsafe_allow_html=True)

                r1, r2, r3 = st.columns(3)

                with r1:
                    st.metric("Selected Product", product)

                with r2:
                    st.metric("Product Price", f"₹{price:,.2f}")

                with r3:
                    st.metric("Predicted Demand", f"{prediction:.2f}")

                st.markdown(
                    '<div class="section-title">Forecast Summary</div>',
                    unsafe_allow_html=True
                )

                st.markdown(f"""
                <div class="welcome-card">
                    <p><b>Product:</b> {product}</p>
                    <p><b>Product Price:</b> ₹{price:,.2f}</p>
                    <p><b>Forecast Date:</b> {selected_date}</p>
                    <p><b>Predicted Demand:</b> {prediction:.2f} units</p>
                </div>
                """, unsafe_allow_html=True)

                st.markdown(
                    '<div class="section-title">Demand Visualization</div>',
                    unsafe_allow_html=True
                )

                chart_data = pd.DataFrame({
                    "Product": [product],
                    "Predicted Demand": [max(0, prediction)]
                })

                st.bar_chart(
                    chart_data,
                    x="Product",
                    y="Predicted Demand",
                    color="#7048E8"
                )
                # Download Prediction Report

                report = pd.DataFrame([{
                    "Product": product,
                    "Price": price,
                    "Forecast Date": str(selected_date),
                    "Predicted Demand": round(prediction, 2)
                }])

                st.download_button(
                    label="📥 Download Prediction Report",
                    data=report.to_csv(index=False).encode("utf-8"),
                    file_name="DemandCast_Prediction_Report.csv",
                    mime="text/csv",
                    use_container_width=True
                )

            except Exception as error:
                st.error(f"Prediction failed: {error}")

# ==========================================
# PREDICTION HISTORY
# ==========================================

elif page == "Prediction History":

    st.markdown("""
    <div class="hero">
        <h1>📚 Prediction History</h1>
        <p>Track your previous demand forecasts</p>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.prediction_history:

        history_df = pd.DataFrame(
            st.session_state.prediction_history
        )

        st.metric(
            "Total Predictions",
            len(history_df)
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "📥 Download History",
            data=history_df.to_csv(index=False).encode("utf-8"),
            file_name="DemandCast_History.csv",
            mime="text/csv"
        )

        if st.button("🗑️ Clear History"):
            st.session_state.prediction_history = []
            st.rerun()

    else:
        st.info("No prediction history available. Generate your first forecast!")
# ==========================================
# ABOUT
# ==========================================
elif page == "Forecast Analytics":
    st.title("📈 Forecast Analytics")
    st.write("Analyze your demand predictions")

    if st.session_state.prediction_history:
        analytics_df = pd.DataFrame(
            st.session_state.prediction_history
        )

        st.subheader("📊 Product-wise Predicted Demand")

        product_summary = analytics_df.groupby("Product")[
            "Predicted Demand"
        ].mean()

        st.bar_chart(product_summary)

        st.subheader("📈 Prediction Trend")

        st.line_chart(
            analytics_df["Predicted Demand"]
        )

        st.subheader("🏆 Demand Insights")

        st.metric(
            "Highest Predicted Demand",
            round(analytics_df["Predicted Demand"].max(), 2)
        )

        st.metric(
            "Lowest Predicted Demand",
            round(analytics_df["Predicted Demand"].min(), 2)
        )

    else:
        st.info("Generate predictions first to view analytics.")
elif page == "Prediction History":
    st.title("📚 Prediction History")
    st.write("Track your previous demand forecasts")

    if st.session_state.prediction_history:
        history_df = pd.DataFrame(st.session_state.prediction_history)

        st.metric("Total Predictions", len(history_df))

        st.dataframe(history_df, use_container_width=True)

        st.download_button(
            "📥 Download History",
            data=history_df.to_csv(index=False).encode("utf-8"),
            file_name="DemandCast_History.csv",
            mime="text/csv"
        )

        if st.button("🗑️ Clear History"):
            st.session_state.prediction_history = []
            st.rerun()
    else:
        st.info("No prediction history available yet.")
elif page == "Product Insights":
    st.title("🏆 Product Performance Insights")
    st.write("Understand how your products are performing.")

    if st.session_state.prediction_history:
        insights_df = pd.DataFrame(
            st.session_state.prediction_history
        )

        product_summary = insights_df.groupby("Product")[
            "Predicted Demand"
        ].mean().sort_values(ascending=False)

        st.subheader("📊 Product Demand Comparison")
        st.bar_chart(product_summary)

        best_product = product_summary.idxmax()
        lowest_product = product_summary.idxmin()

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "🏆 Highest Demand Product",
                best_product,
                round(product_summary.max(), 2)
            )

        with col2:
            st.metric(
                "📉 Lowest Demand Product",
                lowest_product,
                round(product_summary.min(), 2)
            )

        st.subheader("💡 Smart Business Recommendations")

        st.success(
            f"Consider maintaining sufficient stock of {best_product} "
            "because it has the highest average predicted demand."
        )

        st.info(
            f"Monitor the demand for {lowest_product} "
            "and review its pricing and marketing."
        )

    else:
        st.info("Generate predictions first to view product insights.")
elif page == "About":

    st.markdown("""
    <div class="hero">
        <h1>ℹ️ About DemandCast</h1>
        <p>Discover the technology behind intelligent forecasting</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="welcome-card">
        <h2>🎯 Project Overview</h2>
        <p>
        DemandCast is an AI-powered sales and demand forecasting
        application developed using Python, Machine Learning
        and Streamlit.
        </p>

        <h2>🎯 Project Objective</h2>
        <p>
        To estimate future product demand using product price,
        product information and date-related features.
        </p>

        <h2>💻 Technologies Used</h2>
        <p>
        🐍 Python<br>
        🐼 Pandas<br>
        🤖 Scikit-learn<br>
        📦 Joblib<br>
        🎨 Streamlit<br>
        </p>

        <h2>📦 Supported Products</h2>
        <p>
        💻 Laptop<br>
        🎧 Headphones<br>
        📱 Mobile
        </p>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown("""
<div class="footer">
    <b>DemandCast</b> | AI-Powered Demand Forecasting System
    <br>
    Smarter Forecast. Greater Growth.
</div>
""", unsafe_allow_html=True)
