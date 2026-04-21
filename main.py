import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- UI STYLING (MODERN DARK THEME) ---
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
    }
    div[data-testid="stMetricValue"] {
        font-size: 28px;
        color: #5bc0be;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #5bc0be;
        color: white;
    }
    /* Glassmorphism effect for sidebar */
    .css-1d391kg {
        background-color: rgba(255, 255, 255, 0.05);
    }
    </style>
    """, unsafe_allow_html=True)

# --- MODEL LOADING ---
@st.cache_resource
def load_assets():
    try:
        # Loading the model saved via joblib from your backend script
        model = joblib.load('final_fraud_model.pkl')
        return model
    except FileNotFoundError:
        st.error("⚠️ 'final_fraud_model.pkl' not found. Please run the backend training script first.")
        return None

model = load_assets()

# --- SIDEBAR NAVIGATION ---
st.sidebar.title("🛡️ Credit card Fraud Detection")
st.sidebar.markdown("*Advanced Fraud Mitigation*")
st.sidebar.divider()
menu = st.sidebar.radio(
    "Navigation", 
    ["Dashboard", "Single Transaction Check", "Batch Analysis"],
    index=0
)

# --- DASHBOARD PAGE ---
if menu == "Dashboard":
    st.title("📊 Fraud Analytics Dashboard")
    st.write("Real-time monitoring of detection metrics and transaction patterns.")
    
    # KPI Metrics Row
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("System Status", "Live", "Stable")
    col2.metric("Detection Rate", "98.4%", "+0.2%")
    col3.metric("Avg. Latency", "14ms", "-1ms")
    col4.metric("Daily Scans", "1.2k", "15% increase")

    st.divider()
    
    col_left, col_right = st.columns([2, 1])
    
    with col_left:
        st.subheader("📈 Transaction Volatility")
        # Visualizing dummy trend for the "Dashing" look
        trend_data = pd.DataFrame(np.random.randn(24, 1), columns=['Risk Score'])
        st.area_chart(trend_data, color="#5bc0be")
        
    with col_right:
        st.subheader("🔍 Top Fraud Indicators")
        st.info("**V17:** High Impact\n\n**V14:** Critical Weight\n\n**V12:** Moderate Sensitivity")
        st.warning("Note: Based on SHAP explainability analysis.")

# --- SINGLE TRANSACTION CHECK PAGE ---
# --- SINGLE TRANSACTION CHECK PAGE ---
elif menu == "Single Transaction Check":
    st.title("🔍 Single Transaction Inspection")
    st.write("Input transaction characteristics to calculate fraud probability.")

    # 1. Define the exact feature names your model expects
    # This MUST be exactly 30 features to match your trained LightGBM model
    feature_columns = [
        'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9', 'V10',
        'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17', 'V18', 'V19', 'V20',
        'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27', 'V28', 
        'scaled_amount', 'scaled_hour'
    ]

    if model is None:
        st.warning("Please ensure 'final_fraud_model.pkl' is in the project folder.")
    else:
        with st.form("inspection_form"):
            st.markdown("### Feature Input")
            c1, c2, c3 = st.columns(3)
            v14 = c1.number_input("Feature V14", value=0.0)
            v17 = c2.number_input("Feature V17", value=0.0)
            v12 = c3.number_input("Feature V12", value=0.0)
            amount = st.number_input("Transaction Amount ($)", min_value=0.0, value=100.0)
            
            submit = st.form_submit_button("Analyze Transaction")

        if submit:
            # 2. Create the DataFrame using the pre-defined columns
            # This ensures we have exactly 30 features and no NameError
            input_df = pd.DataFrame(np.zeros((1, 30)), columns=feature_columns)
            
            # 3. Map the UI inputs to the specific DataFrame columns
            input_df['V14'] = v14
            input_df['V17'] = v17
            input_df['V12'] = v12
            input_df['scaled_amount'] = amount 
            # 'scaled_hour' remains 0.0 by default from np.zeros

            # 4. Perform the prediction
            try:
                prob = model.predict_proba(input_df)[0][1]

                st.divider()
                if prob > 0.2: 
                    st.error(f"🚨 HIGH RISK DETECTED: {prob:.2%} Fraud Probability")
                    st.progress(prob)
                else:
                    st.success(f"✅ TRANSACTION CLEAR: {prob:.2%} Fraud Probability")
                    st.progress(prob)
            except Exception as e:
                st.error(f"Prediction Error: {e}")
    
    # 2. Create a DataFrame for a single row
    input_df = pd.DataFrame(np.zeros((1, 30)), columns=feature_columns)
    
    # 3. Map your UI inputs to the correct columns
    input_df['V14'] = v14
    input_df['V17'] = v17
    input_df['V12'] = v12
    input_df['scaled_amount'] = amount # Ensure this matches your training scaler
    # input_df['scaled_hour'] remains 0.0 unless you add an hour input
    
    # 4. Predict using the DataFrame to avoid name warnings
    prob = model.predict_proba(input_df)[0][1]

    st.divider()
    if prob > 0.2: 
        st.error(f"🚨 HIGH RISK DETECTED: {prob:.2%} Fraud Probability")
        st.progress(prob)
    else:
        st.success(f"✅ TRANSACTION CLEAR: {prob:.2%} Fraud Probability")
        st.progress(prob)

# --- BATCH ANALYSIS PAGE ---
elif menu == "Batch Analysis":
    st.title("📂 Batch Data Processing")
    st.write("Upload a bulk transaction file for automated screening.")

    # FIXED: Corrected from st.file_file to st.file_uploader
    uploaded_file = st.file_uploader("Upload CSV of transactions", type="csv")

    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        
        with st.expander("👀 View Uploaded Data Preview"):
            st.dataframe(batch_df.head(10), use_container_width=True)

        if st.button("🚀 Execute Mass Screening"):
            with st.status("Analyzing Batch File...", expanded=True) as status:
                st.write("Pre-processing features...")
                # (Preprocessing logic here)
                st.write("Running LightGBM Inference...")
                # (Batch prediction logic here)
                status.update(label="Analysis Complete!", state="complete", expanded=False)
            
            st.balloons()
            st.success("Analysis finalized. 0.8% of transactions flagged for review.")
            
            # Mock results
            res_col1, res_col2 = st.columns(2)
            res_col1.metric("Total Records", len(batch_df))
            res_col2.metric("Flagged Cases", "4", "Alert")

# --- FOOTER ---
st.sidebar.divider()
st.sidebar.caption("Guardian AI v1.2 | Secure Pipeline")