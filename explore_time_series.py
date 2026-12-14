# app.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller, acf, pacf
from scipy import stats

# ---------- Page config ----------
st.set_page_config(page_title="Time Series Lab", layout="wide", page_icon="📈")
st.title("📈 Time Series Analysis Lab")
st.markdown("An interactive toolkit for exploring, transforming, and analyzing time series data.")

# ---------- Session state ----------
if "df" not in st.session_state:
    st.session_state.df = None
if "date_col" not in st.session_state:
    st.session_state.date_col = None
if "value_col" not in st.session_state:
    st.session_state.value_col = None

# ---------- Sidebar: Data loading ----------
st.sidebar.header("1. Load Data")

data_source = st.sidebar.radio(
    "Choose data source:",
    ["Sample Datasets", "Upload CSV"]
)

def load_sample(name):
    if name == "Airline Passengers":
        url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv"
        df = pd.read_csv(url, parse_dates=["Month"])
        return df.set_index("Month")
    elif name == "US Macro (GDP, CPI)":
        dates = pd.date_range("1990-01-01", periods=140, freq="QS")
        gdp_nominal = 6000 * np.exp(0.015 * np.arange(140)) + np.random.normal(0, 100, 140)
        cpi = 100 * np.exp(0.02 * np.arange(140) / 4) + np.random.normal(0, 1, 140)
        return pd.DataFrame({"Nominal_GDP": gdp_nominal, "CPI": cpi}, index=dates)
    elif name == "Monthly Sales (Synthetic)":
        dates = pd.date_range("2018-01-01", periods=84, freq="MS")
        trend = np.linspace(100, 200, 84)
        seasonal = 20 * np.sin(2 * np.pi * np.arange(84) / 12)
        noise = np.random.normal(0, 5, 84)
        return pd.DataFrame({"Sales": trend + seasonal + noise}, index=dates)
    return None

if data_source == "Sample Datasets":
    sample = st.sidebar.selectbox(
        "Sample dataset",
        ["Airline Passengers", "US Macro (GDP, CPI)", "Monthly Sales (Synthetic)"]
    )
    if st.sidebar.button("Load Sample"):
        st.session_state.df = load_sample(sample)
        st.session_state.date_col = st.session_state.df.index.name or "index"
        st.session_state.value_col = st.session_state.df.columns[0]
else:
    uploaded = st.sidebar.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded is not None:
        st.session_state.df = pd.read_csv(uploaded)

# ---------- Tabs (Tutorial always visible) ----------
tab_tut, tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📚 Tutorial",
    "🔍 Raw Data & Visualization",
    "🔧 Transformations",
    "📈 Growth Rates",
    "🌀 Decomposition",
    "📊 Statistical Properties"
])

# ========== TAB 0: TUTORIAL ==========
with tab_tut:
    st.header("📚 Welcome to the Time Series Lab Tutorial")
    st.markdown(
        """
        This tutorial walks you through **every feature** of the app. Follow the sections in order
        to build a complete time-series workflow: **load → visualize → transform → analyze**.
        """
    )

    with st.expander("🚀 1. Getting Started — Loading Data", expanded=True):
        st.markdown(
            """
            **Two ways to load data** (use the sidebar on the left):

            1. **Sample Datasets** — pick one and click **Load Sample**:
               - **Airline Passengers**: classic monthly series with trend + seasonality + exponential growth.
               - **US Macro (GDP, CPI)**: quarterly data with a *Nominal_GDP* and *CPI* column → perfect for **nominal vs real**.
               - **Monthly Sales (Synthetic)**: clean trend + seasonality + noise for practice.
            2. **Upload CSV** — your file must contain:
               - A **date column** (parsable, e.g. `2020-01-01`, `Jan-2020`)
               - At least one **numeric value column**

            **Next**, in the sidebar **2. Configure Columns**:
            - Choose the **date column**.
            - Choose the **value column** you want to analyze.

            **Optional:** use **3. Date Filter** to restrict the sample period.
            """
        )

    with st.expander("🔍 2. Raw Data & Visualization Tab"):
        st.markdown(
            """
            Use this tab to **first look at the data** before transforming anything.

            - **Data preview**: check the first 15 observations.
            - **Metrics**: number of observations, start date, end date.
            - **Time plot**: look for **trend**, **seasonality**, and **variance changes**.
            - **Rolling statistics**: tick *Overlay rolling mean & std* to see if the mean/variance drift over time.

            🔎 **What to look for**
            - Rising trend → suggests **differencing** or **log transform**.
            - Growing amplitude → **multiplicative** seasonality → try **log** first.
            - Sudden spikes → **outliers / irregular** variation.
            """
        )

    with st.expander("🔧 3. Transformations Tab"):
        st.markdown(
            """
            ### Nominal vs Real (deflation)
            Convert a nominal series to a **real** series by dividing by a price index (e.g. CPI with base 100) and multiplying by 100:
            $$y^{\\text{real}}_t = \\frac{y^{\\text{nominal}}_t}{\\text{CPI}_t} \\times 100$$
            Requires a **numeric deflator column** in your dataset (like the *US Macro* sample).

            ### Logarithmic transformation
            $$y^*_t = \\ln(y_t)$$
            Useful when:
            - Variance grows with the level (heteroskedasticity)
            - Growth is exponential (like Airline Passengers)
            - You want **multiplicative** seasonality to become **additive**

            Note: series must be **strictly positive**.

            ### Differencing
            Removes **trend** (or seasonality) to make the series stationary.
            - **First difference**: $\\Delta y_t = y_t - y_{t-1}$
            - **Second difference**: $\\Delta^2 y_t = \\Delta y_t - \\Delta y_{t-1}$
            - **Seasonal difference** (lag = s): $\\Delta_s y_t = y_t - y_{t-s}$ (e.g. s = 12 for monthly data)
            """
        )

    with st.expander("📈 4. Growth Rates Tab"):
        st.markdown(
            """
            Compute the main growth-rate measures economists use:

            | Measure | Formula | When to use |
            |---|---|---|
            | **Discrete growth** | $g_t = \\dfrac{y_t - y_{t-1}}{y_{t-1}}$ | Standard percentage change |
            | **Continuous growth** | $g_t = \\ln\\!\\left(\\dfrac{y_t}{y_{t-1}}\\right)$ | When using log-transformed data, symmetric in ± |
            | **MoM** | $\\dfrac{y_t}{y_{t-1}} - 1$ | Month-on-month change |
            | **YoY** | $\\dfrac{y_t}{y_{t-12}} - 1$ | Same month previous year (removes seasonality) |

            💡 **Tip**: YoY is preferred for strongly seasonal data (e.g. retail sales) because it removes the seasonal pattern.
            """
        )

    with st.expander("🌀 5. Decomposition Tab"):
        st.markdown(
            """
            Decompose the series into **three components**:

            $$y_t = T_t + S_t + R_t \\quad \\text{(additive)}$$
            $$y_t = T_t \\times S_t \\times R_t \\quad \\text{(multiplicative)}$$

            - **Trend (T)**: long-run direction
            - **Seasonal (S)**: repeating pattern of fixed period
            - **Residual (R)**: irregular / random component

            Use **additive** when seasonal amplitude is **constant**; **multiplicative** when amplitude **grows with the level** (like Airline Passengers).

            🔎 **What to check**
            - Residuals should look like **white noise** (centered at 0, no pattern).
            - A Q-Q plot along the 45° line → residuals approximately **normal**.
            """
        )

    with st.expander("📊 6. Statistical Properties Tab"):
        st.markdown(
            """
            Preliminary statistics every time-series analyst reports:

            - **Central tendency & dispersion**: mean, median, std dev, CV
            - **Shape**: skewness, kurtosis
            - **ADF test** (Augmented Dickey-Fuller)
              - $H_0$: series has a unit root (**non-stationary**)
              - If **p < 0.05** → reject $H_0$ → series is likely **stationary**
            - **ACF / PACF**: identify AR/MA order and seasonality
            - **Rolling mean/std**: visual stationarity check
            - **Histogram**: distribution shape
            """
        )

    with st.expander("🎯 7. Guided Exercises"):
        st.markdown(
            """
            Work through these exercises to master the app:

            ### Exercise 1 — Trend & Seasonality
            1. Load **Airline Passengers**.
            2. In **Raw Data & Visualization**, overlay rolling mean (window = 12). Is there a trend?
            3. In **Decomposition**, choose **multiplicative** with period = 12. Do residuals look like noise?

            ### Exercise 2 — Make it Stationary
            1. Still on Airline Passengers, open **Transformations**.
            2. Apply **log transform** → check if variance is stabilized.
            3. Apply **1st difference** → check if mean is stable.
            4. Apply **seasonal difference (lag = 12)** → seasonality removed.
            5. In **Statistical Properties**, run the **ADF test** on your differenced series. Is it stationary?

            ### Exercise 3 — Nominal vs Real
            1. Load **US Macro (GDP, CPI)**.
            2. In **Transformations**, deflate *Nominal_GDP* using *CPI*.
            3. Compare growth in nominal vs real terms — is inflation overstating growth?

            ### Exercise 4 — Growth Rates
            1. Load **Monthly Sales (Synthetic)**.
            2. In **Growth Rates**, compare **MoM vs YoY**. Which is smoother? Why?
            3. Compare **discrete vs continuous** growth — how large is the numerical gap for small changes?

            ### Exercise 5 — Bring Your Own Data
            1. Upload a CSV with your own date column and value column.
            2. Repeat the workflow: **visualize → transform → decompose → test**.
            """
        )

    st.info(
        "💡 **Reminder**: each tab builds on the previous one. "
        "Always **look first** (visualize), **then transform**, and **finally test**."
    )

# ========== DATA PREP (for tabs 1–5) ==========
if st.session_state.df is not None:
    df = st.session_state.df.copy()

    # ---------- Column selection ----------
    st.sidebar.header("2. Configure Columns")
    if isinstance(df.index, pd.DatetimeIndex):
        date_options = ["(index) " + str(df.index.name)] + list(df.columns)
    else:
        date_options = list(df.columns)

    date_col = st.sidebar.selectbox("Date column", date_options)
    value_options = [c for c in df.columns if c != date_col]
    value_col = st.sidebar.selectbox(
        "Value column",
        value_options,
        index=value_options.index(st.session_state.value_col)
              if st.session_state.value_col in value_options else 0
    )

    if date_col.startswith("(index)"):
        series = df[value_col].copy()
    else:
        try:
            df[date_col] = pd.to_datetime(df[date_col])
            series = df.set_index(date_col)[value_col].copy()
        except Exception as e:
            st.error(f"Could not parse date column: {e}")
            st.stop()

    series = pd.to_numeric(series, errors="coerce").dropna()
    series = series.sort_index()

    # Filter range
    st.sidebar.header("3. Date Filter")
    if len(series) > 1:
        min_d = series.index.min()
        max_d = series.index.max()
        date_range = st.sidebar.date_input("Date range", [min_d, max_d])
        if len(date_range) == 2:
            series = series.loc[pd.Timestamp(date_range[0]):pd.Timestamp(date_range[1])]

    st.session_state.series = series

    # ========== TAB 1: Raw Data & Visualization ==========
    with tab1:
        st.subheader("Raw Data Preview")
        col1, col2 = st.columns([2, 1])
        with col1:
            st.dataframe(series.head(15), use_container_width=True)
        with col2:
            st.metric("Observations", len(series))
            st.metric("Start", str(series.index.min().date() if hasattr(series.index.min(), 'date') else series.index.min()))
            st.metric("End", str(series.index.max().date() if hasattr(series.index.max(), 'date') else series.index.max()))

        st.subheader("Time Series Plot")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=series.index, y=series.values, mode="lines+markers", name=value_col))
        fig.update_layout(title=f"{value_col} over Time", xaxis_title="Date", yaxis_title=value_col,
                          template="plotly_white", height=450)
        st.plotly_chart(fig, use_container_width=True)

        show_rolling = st.checkbox("Overlay rolling mean & std", value=False)
        if show_rolling:
            window = st.slider("Rolling window", 2, max(2, len(series) // 2), min(12, max(2, len(series) // 4)))
            roll_mean = series.rolling(window).mean()
            roll_std = series.rolling(window).std()
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=series.index, y=series, name="Original", opacity=0.5))
            fig2.add_trace(go.Scatter(x=series.index, y=roll_mean, name=f"Rolling Mean ({window})"))
            fig2.add_trace(go.Scatter(x=series.index, y=roll_std, name=f"Rolling Std ({window})"))
            fig2.update_layout(template="plotly_white", height=450, title="Rolling Statistics")
            st.plotly_chart(fig2, use_container_width=True)

    # ========== TAB 2: Transformations ==========
    with tab2:
        st.subheader("Nominal vs Real (Deflation)")
        st.markdown(
            "Deflate a nominal series using a price index (e.g., CPI) to obtain a **real** series. "
            "Select a deflator column from your dataset (e.g., CPI with base = 100)."
        )
        num_cols = [c for c in df.columns if c != date_col and c != value_col
                    and pd.api.types.is_numeric_dtype(df[c])]
        if num_cols:
            deflator_col = st.selectbox("Deflator column (price index)", num_cols)
            try:
                if date_col.startswith("(index)"):
                    deflator = df[deflator_col]
                else:
                    deflator = df.set_index(pd.to_datetime(df[date_col]))[deflator_col]
                deflator = deflator.reindex(series.index).interpolate()
                real_series = series / deflator * 100
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=series.index, y=series, name="Nominal"))
                fig.add_trace(go.Scatter(x=series.index, y=real_series, name="Real (deflated)"))
                fig.update_layout(title="Nominal vs Real Series", template="plotly_white", height=450)
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.warning(f"Could not deflate: {e}")
        else:
            st.info("No numeric deflator column available. Upload data with a price index column to use deflation.")

        st.subheader("Logarithmic Transformation")
        st.markdown("Log transform stabilizes variance and linearizes exponential growth.")
        if (series <= 0).any():
            st.warning("Series contains non-positive values; log transform will drop/NaN them.")
        log_series = np.log(series.where(series > 0))
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=series.index, y=series, name="Original", yaxis="y"))
        fig.add_trace(go.Scatter(x=series.index, y=log_series, name="log(y)", yaxis="y2"))
        fig.update_layout(
            title="Original vs Log-Transformed",
            template="plotly_white",
            height=450,
            yaxis=dict(title="Original"),
            yaxis2=dict(title="log(y)", overlaying="y", side="right"),
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Differencing")
        d_order = st.radio("Differencing order", [0, 1, 2], horizontal=True)
        diff_series = series.copy()
        if d_order == 1:
            diff_series = series.diff().dropna()
        elif d_order == 2:
            diff_series = series.diff().diff().dropna()

        do_seasonal_diff = st.checkbox("Apply seasonal differencing (lag = s)", value=False)
        if do_seasonal_diff:
            s_lag = st.number_input("Seasonal lag (s)", min_value=2, max_value=24, value=12)
            diff_series = diff_series.diff(int(s_lag)).dropna()
            st.caption(f"After seasonal differencing (lag={s_lag})")

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=diff_series.index, y=diff_series.values, mode="lines", name="Differenced"))
        fig.update_layout(title=f"Differenced Series (d={d_order})", template="plotly_white", height=400)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Side-by-Side Comparison")
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Original", "Transformed"))
        fig.add_trace(go.Scatter(x=series.index, y=series, name="Original"), row=1, col=1)
        fig.add_trace(go.Scatter(x=diff_series.index, y=diff_series, name="Differenced"), row=1, col=2)
        fig.update_layout(template="plotly_white", height=400, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    # ========== TAB 3: Growth Rates ==========
    with tab3:
        st.subheader("Growth Rate Transformations")
        st.markdown(
            "Compute discrete and continuous growth rates. "
            "**Discrete** compounding: $g_t = \\frac{y_t - y_{t-1}}{y_{t-1}}$  \n"
            "**Continuous** compounding: $g_t = \\ln(y_t / y_{t-1})$  \n"
            "**MoM**: period-to-period | **YoY**: same period previous year"
        )

        if (series <= 0).any():
            st.warning("Non-positive values present; some growth rates may be undefined (NaN).")

        discrete_growth = series.pct_change()
        continuous_growth = np.log(series).diff()
        mom = series.pct_change(periods=1)
        try:
            yoy = series.pct_change(periods=12)
        except Exception:
            yoy = series.pct_change(periods=4)

        fig = make_subplots(rows=2, cols=2, subplot_titles=(
            "Discrete Growth (period-to-period)",
            "Continuous Growth (log-difference)",
            "MoM Growth (%)",
            "YoY Growth (%)"
        ))
        fig.add_trace(go.Scatter(x=discrete_growth.index, y=discrete_growth, mode="lines"), row=1, col=1)
        fig.add_trace(go.Scatter(x=continuous_growth.index, y=continuous_growth, mode="lines"), row=1, col=2)
        fig.add_trace(go.Scatter(x=mom.index, y=mom * 100, mode="lines"), row=2, col=1)
        fig.add_trace(go.Scatter(x=yoy.index, y=yoy * 100, mode="lines"), row=2, col=2)
        fig.update_layout(template="plotly_white", height=650, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Summary Table")
        growth_table = pd.DataFrame({
            "Discrete Growth": discrete_growth,
            "Continuous Growth": continuous_growth,
            "MoM (%)": mom * 100,
            "YoY (%)": yoy * 100,
        })
        st.dataframe(growth_table.tail(20), use_container_width=True)

        st.download_button("Download Growth Rates CSV", growth_table.to_csv().encode(),
                           "growth_rates.csv", "text/csv")

    # ========== TAB 4: Decomposition ==========
    with tab4:
        st.subheader("Seasonal Decomposition (Trend, Seasonal, Residual)")
        st.markdown(
            "We decompose the series to isolate **trend**, **seasonal (cyclical)**, and **irregular (residual)** components."
        )

        decomp_model = st.radio("Decomposition model", ["additive", "multiplicative"], horizontal=True)
        try:
            period = st.number_input("Seasonal period", min_value=2, max_value=24, value=12)
            s = series.copy()
            if not isinstance(s.index, pd.DatetimeIndex):
                st.warning("Decomposition requires a datetime index.")
            else:
                decomp = seasonal_decompose(s, model=decomp_model, period=int(period), extrapolate_trend="freq")
                fig = make_subplots(rows=4, cols=1, shared_xaxes=True,
                                    subplot_titles=("Observed", "Trend", "Seasonal (Cyclical)", "Residual (Irregular)"))
                fig.add_trace(go.Scatter(x=s.index, y=s, name="Observed"), row=1, col=1)
                fig.add_trace(go.Scatter(x=s.index, y=decomp.trend, name="Trend"), row=2, col=1)
                fig.add_trace(go.Scatter(x=s.index, y=decomp.seasonal, name="Seasonal"), row=3, col=1)
                fig.add_trace(go.Scatter(x=s.index, y=decomp.resid, name="Residual"), row=4, col=1)
                fig.update_layout(template="plotly_white", height=800, showlegend=False,
                                  title=f"{decomp_model.capitalize()} Decomposition")
                st.plotly_chart(fig, use_container_width=True)

                st.subheader("Isolated Components")
                col_a, col_b = st.columns(2)
                with col_a:
                    st.markdown("**Cyclical / Seasonal Component**")
                    fig_c = go.Figure(go.Scatter(x=s.index, y=decomp.seasonal, mode="lines", line=dict(color="green")))
                    fig_c.update_layout(template="plotly_white", height=300, showlegend=False)
                    st.plotly_chart(fig_c, use_container_width=True)
                with col_b:
                    st.markdown("**Irregular / Residual Component**")
                    fig_r = go.Figure(go.Scatter(x=s.index, y=decomp.resid, mode="lines", line=dict(color="red")))
                    fig_r.update_layout(template="plotly_white", height=300, showlegend=False)
                    st.plotly_chart(fig_r, use_container_width=True)

                st.subheader("Residual Diagnostics")
                resid = decomp.resid.dropna()
                col1, col2 = st.columns(2)
                with col1:
                    fig_h = go.Figure(go.Histogram(x=resid, nbinsx=20, name="Residuals"))
                    fig_h.update_layout(title="Residual Distribution", template="plotly_white", height=350)
                    st.plotly_chart(fig_h, use_container_width=True)
                with col2:
                    fig_qq = go.Figure()
                    (osm, osr), (slope, intercept, r) = stats.probplot(resid, dist="norm")
                    fig_qq.add_trace(go.Scatter(x=osm, y=osr, mode="markers", name="Residuals"))
                    fig_qq.add_trace(go.Scatter(x=osm, y=slope * osm + intercept, mode="lines", name="Fit"))
                    fig_qq.update_layout(title="Q-Q Plot", template="plotly_white", height=350)
                    st.plotly_chart(fig_qq, use_container_width=True)
        except Exception as e:
            st.error(f"Decomposition failed: {e}")

    # ========== TAB 5: Statistical Properties ==========
    with tab5:
        st.subheader("Preliminary Statistical Properties")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Mean", f"{series.mean():.4f}")
        col2.metric("Std Dev", f"{series.std():.4f}")
        col3.metric("Min", f"{series.min():.4f}")
        col4.metric("Max", f"{series.max():.4f}")

        col5, col6, col7, col8 = st.columns(4)
        col5.metric("Median", f"{series.median():.4f}")
        col6.metric("Skewness", f"{series.skew():.4f}")
        col7.metric("Kurtosis", f"{series.kurtosis():.4f}")
        col8.metric("CV (std/mean)", f"{series.std() / series.mean():.4f}" if series.mean() != 0 else "n/a")

        with st.expander("Descriptive statistics table"):
            st.dataframe(series.describe().to_frame().T, use_container_width=True)

        st.subheader("Stationarity Check (Augmented Dickey-Fuller Test)")
        try:
            adf_result = adfuller(series.dropna(), autolag="AIC")
            st.write(f"**ADF Statistic:** {adf_result[0]:.4f}")
            st.write(f"**p-value:** {adf_result[1]:.4f}")
            st.write("**Critical Values:**")
            for k, v in adf_result[4].items():
                st.write(f"  - {k}: {v:.4f}")
            if adf_result[1] < 0.05:
                st.success("✅ p < 0.05 → Reject H0: Series is likely stationary.")
            else:
                st.warning("⚠️ p >= 0.05 → Fail to reject H0: Series may be non-stationary (consider differencing).")
        except Exception as e:
            st.warning(f"ADF test failed: {e}")

        st.subheader("Autocorrelation (ACF) & Partial Autocorrelation (PACF)")
        try:
            n_lags = st.slider("Number of lags", 5, min(60, max(6, len(series) // 2)),
                               min(30, max(5, len(series) // 4)))
            acf_vals = acf(series.dropna(), nlags=n_lags, fft=False)
            pacf_vals = pacf(series.dropna(), nlags=n_lags)

            fig = make_subplots(rows=1, cols=2, subplot_titles=("ACF", "PACF"))
            fig.add_trace(go.Bar(x=list(range(len(acf_vals))), y=acf_vals, name="ACF"), row=1, col=1)
            fig.add_trace(go.Bar(x=list(range(len(pacf_vals))), y=pacf_vals, name="PACF"), row=1, col=2)

            conf = 1.96 / np.sqrt(len(series))
            for r in [1, 2]:
                fig.add_hline(y=conf, line_dash="dash", line_color="red", row=1, col=r)
                fig.add_hline(y=-conf, line_dash="dash", line_color="red", row=1, col=r)

            fig.update_layout(template="plotly_white", height=400, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.warning(f"ACF/PACF failed: {e}")

        st.subheader("Rolling Statistics")
        window = st.slider("Rolling window size", 2, max(2, len(series) // 2),
                           min(12, max(2, len(series) // 4)))
        roll = pd.DataFrame({
            "Rolling Mean": series.rolling(window).mean(),
            "Rolling Std": series.rolling(window).std(),
            "Rolling Min": series.rolling(window).min(),
            "Rolling Max": series.rolling(window).max(),
        })
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=series.index, y=series, name="Original", opacity=0.4))
        fig.add_trace(go.Scatter(x=roll.index, y=roll["Rolling Mean"], name="Rolling Mean"))
        fig.add_trace(go.Scatter(x=roll.index, y=roll["Rolling Std"], name="Rolling Std"))
        fig.update_layout(template="plotly_white", height=400, title="Rolling Mean & Std")
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Histogram & Distribution")
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=series, nbinsx=30, name="Series Distribution"))
        fig.update_layout(template="plotly_white", height=350, title="Histogram of Series Values")
        st.plotly_chart(fig, use_container_width=True)

else:
    # When no data loaded, show a hint in tabs 1-5
    for t in [tab1, tab2, tab3, tab4, tab5]:
        with t:
            st.info("👈 Load a sample dataset or upload a CSV from the sidebar to begin. "
                    "See the **📚 Tutorial** tab for guided help.")

# Footer
st.markdown("---")
st.caption("Built for teaching time series analysis. Explore each tab to visualize, transform, and analyze your data.")