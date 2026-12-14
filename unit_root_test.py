import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Unit root test imports
from statsmodels.tsa.stattools import adfuller, kpss, zivot_andrews
from arch.unitroot import ADF, PhillipsPerron, DFGLS

# Set page config
st.set_page_config(page_title="Unit Root Testing App", layout="wide")

# --- Custom CSS for Clean Background ---
st.markdown("""
<style>
    .stApp {
        background-color: #f9f9f9;
    }
    .css-1d391kg {
        padding: 2rem;
    }
    h1, h2, h3 {
        color: #2c3e50;
    }
    .stButton>button {
        background-color: #3498db;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# --- Sidebar: Data Upload and Configuration ---
st.sidebar.header("1. Data Upload")
uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.sidebar.write("### Data Preview")
    st.sidebar.dataframe(df.head())

    # Select time column (optional, for plotting)
    time_col = st.sidebar.selectbox("Select Time Column (optional)", options=["None"] + list(df.columns))

    # Select series to test
    series_col = st.sidebar.selectbox("Select Series to Test", options=df.columns)

    # Convert selected series to numeric
    try:
        series = pd.to_numeric(df[series_col], errors='coerce').dropna()
        if len(series) == 0:
            st.sidebar.error("Selected series contains no numeric data.")
            st.stop()
    except Exception as e:
        st.sidebar.error(f"Error processing series: {e}")
        st.stop()

    # Create time index if provided
    if time_col != "None":
        try:
            df[time_col] = pd.to_datetime(df[time_col])
            series.index = df[time_col].iloc[series.index]
        except:
            st.sidebar.warning("Could not parse time column as datetime. Using integer index.")

    # --- Main Tabs ---
    tab_tests, tab_tutorial = st.tabs(["Unit Root Tests", "Tutorial"])

    with tab_tests:
        st.header(f"Testing: {series_col}")

        # Plot series
        st.subheader("Series Plot")
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(series.index, series.values, color='#2c3e50', linewidth=1)
        ax.set_xlabel("Time")
        ax.set_ylabel(series_col)
        st.pyplot(fig)

        # --- Test Configuration ---
        st.sidebar.header("2. Test Configuration")
        test_choice = st.sidebar.selectbox(
            "Select Unit Root Test",
            ["ADF (Augmented Dickey-Fuller)",
             "DF (Dickey-Fuller)",
             "PP (Phillips-Perron)",
             "KPSS",
             "ERS (DF-GLS)",
             "ZA (Zivot-Andrews)"]
        )

        # Common parameters
        trend = st.sidebar.selectbox("Deterministic Trend", ["c", "ct", "n"], index=0,
                                     help="c: constant, ct: constant+trend, n: none")
        max_lags = st.sidebar.number_input("Max Lags (for autolag)", min_value=1, value=12, step=1)

        st.subheader("Test Results")

        if st.button("Run Test"):
            try:
                if "ADF" in test_choice:
                    # statsmodels ADF
                    res = adfuller(series, maxlag=max_lags, regression=trend, autolag='AIC')
                    st.write(f"**ADF Statistic:** {res[0]:.4f}")
                    st.write(f"**p-value:** {res[1]:.4f}")
                    st.write(f"**Lags Used:** {res[2]}")
                    st.write("**Critical Values:**")
                    for k, v in res[4].items():
                        st.write(f"  {k}: {v:.4f}")
                    if res[1] < 0.05:
                        st.success("Reject the null hypothesis of a unit root (at 5% level). Series is likely stationary.")
                    else:
                        st.warning("Fail to reject the null hypothesis of a unit root. Series may be non-stationary.")

                elif "DF" in test_choice:
                    # Dickey-Fuller (no lags) using arch's ADF with lags=0
                    adf_df = ADF(series, lags=0, trend=trend)
                    st.write(f"**DF Statistic:** {adf_df.stat:.4f}")
                    st.write(f"**p-value:** {adf_df.pvalue:.4f}")
                    st.write("**Critical Values:**")
                    for k, v in adf_df.critical_values.items():
                        st.write(f"  {k}: {v:.4f}")

                elif "PP" in test_choice:
                    pp = PhillipsPerron(series, trend=trend, lags=max_lags)
                    st.write(f"**PP Statistic:** {pp.stat:.4f}")
                    st.write(f"**p-value:** {pp.pvalue:.4f}")
                    st.write("**Critical Values:**")
                    for k, v in pp.critical_values.items():
                        st.write(f"  {k}: {v:.4f}")

                elif "KPSS" in test_choice:
                    # KPSS null is stationarity
                    res = kpss(series, regression='c' if trend != 'ct' else 'ct', nlags='auto')
                    st.write(f"**KPSS Statistic:** {res[0]:.4f}")
                    st.write(f"**p-value:** {res[1]:.4f}")
                    st.write(f"**Lags Used:** {res[2]}")
                    st.write("**Critical Values:**")
                    for k, v in res[3].items():
                        st.write(f"  {k}: {v:.4f}")
                    if res[1] < 0.05:
                        st.warning("Reject the null hypothesis of stationarity (at 5% level). Series may have a unit root.")
                    else:
                        st.success("Fail to reject the null hypothesis of stationarity. Series appears stationary.")

                elif "ERS" in test_choice:
                    # DFGLS is ERS
                    ers = DFGLS(series, trend=trend if trend != 'n' else 'c')
                    st.write(f"**ERS (DF-GLS) Statistic:** {ers.stat:.4f}")
                    st.write(f"**p-value:** {ers.pvalue:.4f}")
                    st.write("**Critical Values:**")
                    for k, v in ers.critical_values.items():
                        st.write(f"  {k}: {v:.4f}")

                elif "ZA" in test_choice:
                    res = zivot_andrews(series, regression='c' if trend != 'ct' else 'ct', autolag='AIC')
                    st.write(f"**ZA Statistic:** {res[0]:.4f}")
                    st.write(f"**p-value:** {res[1]:.4f}")
                    st.write(f"**Lags Used:** {res[2]}")
                    st.write(f"**Break Index:** {res[3]}")
                    if res[1] < 0.05:
                        st.success("Reject the null hypothesis of a unit root with structural break (at 5% level). Series is likely trend-stationary with a break.")
                    else:
                        st.warning("Fail to reject the null hypothesis of a unit root with structural break.")

            except Exception as e:
                st.error(f"Error running test: {e}")

    with tab_tutorial:
        st.header("Tutorial: How to Use This App")

        st.markdown("""
        ### 1. Data Preparation
        - Upload a CSV file containing your time series data.
        - The file should have columns with headers. One column should represent the variable you want to test (e.g., GDP, Inflation, Stock Price).
        - Optionally, select a time column. If your time column is in a standard format (YYYY-MM-DD), the app will attempt to parse it for better plotting.

        ### 2. Running Tests
        - **Select Series**: Choose the column you want to test from the sidebar.
        - **Select Test**: Choose from ADF, DF, PP, KPSS, ERS, or ZA.
        - **Configure**:
            - *Deterministic Trend*: Choose 'c' for constant only, 'ct' for constant plus trend, or 'n' for none.
            - *Max Lags*: For tests that automatically select lags (ADF, PP, ZA), this sets the upper bound for lag selection.
        - Click **Run Test** to see the statistic, p-value, and critical values.

        ### 3. Interpreting Results
        - **ADF, DF, PP, ERS, ZA**:
            - **Null Hypothesis**: The series has a unit root (is non-stationary).
            - **Alternative**: The series is stationary (or trend-stationary).
            - **Decision**: If the p-value is **less than 0.05**, you **reject** the null. The series is stationary. If the p-value is greater than 0.05, you fail to reject the null; the series may be non-stationary.
        - **KPSS**:
            - **Null Hypothesis**: The series is stationary.
            - **Alternative**: The series has a unit root.
            - **Decision**: If the p-value is **less than 0.05**, you **reject** the null. The series is non-stationary. If the p-value is greater than 0.05, you fail to reject the null; the series appears stationary.

        ### 4. Note on Missing Tests (LS, SP, PSS)
        - **Lee & Strazicich (LS)** and **SP** tests are specialized. The LS test requires estimating break dates via nonlinear optimization and using specific critical values from the original paper (Lee & Strazicich, 2003). It is not available in standard Python packages. For these, we recommend using the original R code or specialized econometric software.
        - **PSS Bounds Test**: The Pesaran-Shin-Smith test is a cointegration test (for long-run relationships between multiple variables), not a pure unit root test for a single series, so it has been excluded from this app.

        ### 5. Best Practices
        - **Visualize First**: Always plot your series. A visual inspection can reveal trends, breaks, or seasonality that tests might miss.
        - **Use Multiple Tests**: The ADF and KPSS have opposite null hypotheses. Running both provides a robustness check. If ADF rejects (stationary) and KPSS fails to reject (stationary), you have strong evidence for stationarity.
        - **Structural Breaks**: If you suspect a break (e.g., a policy change, financial crisis), use the ZA test instead of ADF.
        """)

        st.info("**Citation Note**: This app uses the `statsmodels` and `arch` Python libraries. Please refer to their documentation for the specific implementations and critical values used.")

else:
    st.title("Welcome to the Unit Root Testing App")
    st.write("Please upload a CSV file in the sidebar to get started.")
    st.write("Alternatively, click the **Tutorial** tab for a guide on how to use this application.")