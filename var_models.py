# var_app.py
# Streamlit application for VAR model analysis
# Run with: streamlit run var_app.py

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import io
import warnings

warnings.filterwarnings('ignore')

from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller, kpss, grangercausalitytests
from statsmodels.stats.diagnostic import acorr_ljungbox
from scipy import stats as sp_stats
from scipy.stats import boxcox
from statsmodels.tsa.seasonal import seasonal_decompose
import statsmodels.api as sm

# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="VAR Model Analysis Suite",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CRYSTAL CLEAR BACKGROUND - CUSTOM CSS
# ============================================================
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #ffffff 0%, #f8fafc 50%, #eef2f7 100%);
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e3a5f 0%, #2c5282 100%);
        border-right: 2px solid #cbd5e0;
    }
    section[data-testid="stSidebar"] * {
        color: #ffffff !important;
    }
    section[data-testid="stSidebar"] .stSelectbox label,
    section[data-testid="stSidebar"] .stMultiSelect label,
    section[data-testid="stSidebar"] .stSlider label,
    section[data-testid="stSidebar"] .stNumberInput label,
    section[data-testid="stSidebar"] .stRadio label,
    section[data-testid="stSidebar"] .stCheckbox label {
        color: #ffffff !important;
        font-weight: 600;
    }
    .main .block-container {
        background-color: rgba(255, 255, 255, 0.85);
        border-radius: 15px;
        padding: 2rem;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.08);
        backdrop-filter: blur(10px);
    }
    h1, h2, h3, h4 {
        color: #1a365d !important;
        font-weight: 700 !important;
    }
    div[data-testid="metric-container"] {
        background-color: #ffffff;
        border: 2px solid #e2e8f0;
        border-radius: 10px;
        padding: 15px;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.06);
    }
    div[data-testid="metric-container"] label {
        color: #4a5568 !important;
    }
    div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
        color: #1a365d !important;
    }
    .dataframe {
        background-color: #ffffff !important;
    }
    .stTabs [data-baseweb="tab-list"] {
        background-color: #f7fafc;
        border-radius: 10px;
        padding: 5px;
    }
    .stTabs [data-baseweb="tab"] {
        color: #2d3748;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background-color: #3182ce !important;
        color: white !important;
        border-radius: 8px;
    }
    .stAlert {
        border-radius: 10px;
    }
    .custom-card {
        background: #ffffff;
        border-left: 5px solid #3182ce;
        border-radius: 8px;
        padding: 20px;
        margin: 10px 0;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.05);
    }
    .method-card {
        background: #f7fafc;
        border-left: 4px solid #38a169;
        border-radius: 6px;
        padding: 12px 16px;
        margin: 6px 0;
        font-size: 0.9em;
    }
    .method-card b {
        color: #1a365d;
    }
    .tutorial-step {
        background: linear-gradient(135deg, #ebf8ff 0%, #f0fff4 100%);
        border-left: 6px solid #3182ce;
        border-radius: 10px;
        padding: 18px 22px;
        margin: 12px 0;
        box-shadow: 0 2px 8px rgba(49, 130, 206, 0.1);
    }
    .tutorial-step h4 {
        margin-top: 0 !important;
        color: #2c5282 !important;
    }
    .tutorial-warning {
        background: #fffaf0;
        border-left: 6px solid #dd6b20;
        border-radius: 8px;
        padding: 14px 18px;
        margin: 10px 0;
    }
    .tutorial-tip {
        background: #f0fff4;
        border-left: 6px solid #38a169;
        border-radius: 8px;
        padding: 14px 18px;
        margin: 10px 0;
    }
    .workflow-box {
        background: #ffffff;
        border: 2px solid #e2e8f0;
        border-radius: 10px;
        padding: 15px;
        margin: 8px 0;
        text-align: center;
        font-weight: 600;
        color: #1a365d;
    }
    .formula-box {
        background: #1a202c;
        color: #f7fafc;
        border-radius: 8px;
        padding: 15px 20px;
        margin: 10px 0;
        font-family: 'Courier New', monospace;
        font-size: 1.05em;
        overflow-x: auto;
    }
    .js-plotly-plot {
        background-color: #ffffff;
        border-radius: 10px;
        padding: 10px;
    }
    section[data-testid="stSidebar"] .method-card {
        background: rgba(255, 255, 255, 0.12);
        border-left: 4px solid #f6e05e;
        color: #ffffff !important;
    }
    section[data-testid="stSidebar"] .method-card b {
        color: #fefcbf !important;
    }
    /* Make sidebar expander text visible */
    section[data-testid="stSidebar"] .streamlit-expanderHeader,
    section[data-testid="stSidebar"] details summary {
        color: #ffffff !important;
        background: rgba(255, 255, 255, 0.1) !important;
        border-radius: 8px;
        padding: 8px 12px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# TRANSFORMATION METHODS CATALOG
# ============================================================
TRANSFORMATION_METHODS = {
    "None (Levels)": {
        "description": "No transformation. Use when the series is already stationary.",
        "when_to_use": "Already stationary series, or when theory requires levels.",
        "requires_positive": False,
        "requires_seasonal": False,
    },
    "First Difference (d=1)": {
        "description": "Compute yₜ − yₜ₋₁. Removes a stochastic/linear trend.",
        "when_to_use": "Series has unit root (random walk); most common fix.",
        "requires_positive": False,
        "requires_seasonal": False,
    },
    "Second Difference (d=2)": {
        "description": "Compute Δ²yₜ. Removes a quadratic trend.",
        "when_to_use": "First difference still shows a trend; rare.",
        "requires_positive": False,
        "requires_seasonal": False,
    },
    "Seasonal Difference (D=1)": {
        "description": "Compute yₜ − yₜ₋ₛ. Removes seasonal unit root.",
        "when_to_use": "Clear seasonal pattern (e.g., quarterly, monthly).",
        "requires_positive": False,
        "requires_seasonal": True,
    },
    "Log (Level)": {
        "description": "Apply natural log. Stabilizes variance for positive, right-skewed series.",
        "when_to_use": "Positive series with growing variance; no trend removal.",
        "requires_positive": True,
        "requires_seasonal": False,
    },
    "Log Difference (dlog)": {
        "description": "Δlog(yₜ) ≈ growth rate. Stabilizes variance AND removes trend.",
        "when_to_use": "Positive trending series (e.g., GDP, prices). Very common in macro.",
        "requires_positive": True,
        "requires_seasonal": False,
    },
    "Log Seasonal Difference": {
        "description": "Δₛlog(yₜ). Growth rate with seasonal differencing.",
        "when_to_use": "Positive series with seasonal pattern and trend.",
        "requires_positive": True,
        "requires_seasonal": True,
    },
    "Detrend (Linear)": {
        "description": "Regress series on time and use residuals.",
        "when_to_use": "Deterministic (linear) trend; not for stochastic trends.",
        "requires_positive": False,
        "requires_seasonal": False,
    },
    "Deseasonalize (Additive)": {
        "description": "Subtract estimated seasonal component from classical decomposition.",
        "when_to_use": "Series has stable seasonal pattern but stationary otherwise.",
        "requires_positive": False,
        "requires_seasonal": True,
    },
    "Box-Cox": {
        "description": "Optimal power transform yᵞ. Picks λ to normalize and stabilize variance.",
        "when_to_use": "Non-normal, heteroskedastic positive series.",
        "requires_positive": True,
        "requires_seasonal": False,
    },
    "Percent Change": {
        "description": "Compute (yₜ/yₜ₋₁ − 1) × 100. Like dlog but in percentage points.",
        "when_to_use": "Positive series; interpretable growth rates in %.",
        "requires_positive": True,
        "requires_seasonal": False,
    },
    "Standardize (Z-score)": {
        "description": "(yₜ − mean) / std. Rescales to mean 0, std 1.",
        "when_to_use": "Variance stabilization only; does NOT remove trend.",
        "requires_positive": False,
        "requires_seasonal": False,
    },
}


# ============================================================
# TRANSFORMATION FUNCTIONS
# ============================================================

def apply_difference(series, order=1, seasonal=False, seasonal_period=4):
    if seasonal:
        return series.diff(periods=seasonal_period * order).dropna()
    return series.diff(periods=order).dropna()


def apply_log_transform(series, shift_if_needed=True):
    shift = 0
    if (series <= 0).any():
        if shift_if_needed:
            shift = abs(series.min()) + 1
    return np.log(series + shift), shift


def apply_detrend(series):
    x = np.arange(len(series))
    mask = ~series.isna()
    coeffs = np.polyfit(x[mask], series[mask], 1)
    trend = np.polyval(coeffs, x)
    detrended = series - trend
    return pd.Series(detrended, index=series.index), coeffs


def apply_deseasonalize(series, period=4):
    if len(series) < 2 * period:
        return series, None
    try:
        decomp = seasonal_decompose(series, model='additive', period=period, extrapolate_trend='freq')
        return series - decomp.seasonal, decomp.seasonal[:period]
    except:
        return series, None


def apply_boxcox(series):
    shift = 0
    if (series <= 0).any():
        shift = abs(series.min()) + 1
    transformed, lam = boxcox(series + shift)
    return pd.Series(transformed, index=series.index), lam, shift


def apply_percent_change(series):
    return (series / series.shift(1) - 1) * 100


def apply_standardize(series):
    return (series - series.mean()) / series.std()


def apply_transform(series, method, **kwargs):
    """Apply transformation and return (transformed_series, meta_dict)."""
    meta = {}
    if method == "None (Levels)":
        return series.dropna(), meta
    elif method == "First Difference (d=1)":
        return apply_difference(series, order=1).dropna(), meta
    elif method == "Second Difference (d=2)":
        return apply_difference(series, order=2).dropna(), meta
    elif method == "Seasonal Difference (D=1)":
        period = kwargs.get('seasonal_period', 4)
        meta['seasonal_period'] = period
        return apply_difference(series, order=1, seasonal=True, seasonal_period=period).dropna(), meta
    elif method == "Log (Level)":
        result, shift = apply_log_transform(series)
        meta['shift'] = shift
        return result.dropna(), meta
    elif method == "Log Difference (dlog)":
        logged, shift = apply_log_transform(series)
        meta['shift'] = shift
        return logged.diff().dropna(), meta
    elif method == "Log Seasonal Difference":
        period = kwargs.get('seasonal_period', 4)
        logged, shift = apply_log_transform(series)
        meta['shift'] = shift
        meta['seasonal_period'] = period
        return logged.diff(periods=period).dropna(), meta
    elif method == "Detrend (Linear)":
        result, coeffs = apply_detrend(series)
        meta['trend_coeffs'] = coeffs
        return result.dropna(), meta
    elif method == "Deseasonalize (Additive)":
        period = kwargs.get('seasonal_period', 4)
        result, seasonal = apply_deseasonalize(series, period)
        meta['seasonal_pattern'] = seasonal
        meta['seasonal_period'] = period
        return result.dropna(), meta
    elif method == "Box-Cox":
        result, lam, shift = apply_boxcox(series)
        meta['lambda'] = lam
        meta['shift'] = shift
        return result.dropna(), meta
    elif method == "Percent Change":
        return apply_percent_change(series).dropna(), meta
    elif method == "Standardize (Z-score)":
        result = apply_standardize(series)
        meta['mean'] = series.mean()
        meta['std'] = series.std()
        return result.dropna(), meta
    else:
        return series.dropna(), meta


def inverse_transform(forecast, method, original_series, meta=None):
    """Inverse transform forecasts back to original scale."""
    if meta is None:
        meta = {}
    fc = forecast.copy()
    try:
        if method == "First Difference (d=1)":
            last_val = original_series.iloc[-1]
            fc = last_val + fc.cumsum()
        elif method == "Second Difference (d=2)":
            d1_last = original_series.diff().dropna().iloc[-1]
            fc_d1 = d1_last + fc.cumsum()
            last_val = original_series.iloc[-1]
            fc = last_val + fc_d1.cumsum()
        elif method == "Seasonal Difference (D=1)":
            period = meta.get('seasonal_period', 4)
            recent = original_series.iloc[-period:].values
            n = len(fc)
            full = np.zeros(n)
            for i in range(n):
                full[i] = fc.iloc[i] + (recent[i % period] if i < period else full[i - period])
            fc = pd.Series(full, index=fc.index)
        elif method == "Log (Level)":
            shift = meta.get('shift', 0)
            fc = np.exp(fc) - shift
        elif method == "Log Difference (dlog)":
            shift = meta.get('shift', 0)
            last_log = np.log(original_series.iloc[-1] + shift)
            fc = np.exp(last_log + fc.cumsum()) - shift
        elif method == "Log Seasonal Difference":
            shift = meta.get('shift', 0)
            period = meta.get('seasonal_period', 4)
            logged = np.log(original_series + shift)
            recent_log = logged.iloc[-period:].values
            n = len(fc)
            full = np.zeros(n)
            for i in range(n):
                full[i] = fc.iloc[i] + (recent_log[i % period] if i < period else full[i - period])
            fc = np.exp(full) - shift
        elif method == "Box-Cox":
            lam = meta.get('lambda', 1)
            shift = meta.get('shift', 0)
            if abs(lam) < 1e-10:
                fc = np.exp(fc) - shift
            else:
                fc = np.power(lam * fc + 1, 1 / lam) - shift
        elif method == "Detrend (Linear)":
            x = np.arange(len(original_series), len(original_series) + len(fc))
            coeffs = meta.get('trend_coeffs')
            if coeffs is not None:
                fc = fc + np.polyval(coeffs, x)
        elif method == "Deseasonalize (Additive)":
            seasonal = meta.get('seasonal_pattern')
            if seasonal is not None:
                n = len(fc)
                period = len(seasonal)
                seasonal_vals = np.array([seasonal.iloc[i % period] for i in range(n)])
                fc = pd.Series(fc.values + seasonal_vals, index=fc.index)
        elif method == "Percent Change":
            last_val = original_series.iloc[-1]
            growth = 1 + fc / 100
            fc = last_val * growth.cumprod()
        elif method == "Standardize (Z-score)":
            mean = meta.get('mean', 0)
            std = meta.get('std', 1)
            fc = fc * std + mean
    except Exception:
        pass
    return fc


# ============================================================
# HELPER FUNCTIONS
# ============================================================

@st.cache_data
def load_data(file):
    if file.name.endswith('.csv'):
        return pd.read_csv(file)
    elif file.name.endswith(('.xlsx', '.xls')):
        return pd.read_excel(file)
    else:
        st.error("Unsupported file format.")
        return None


def generate_sample_data(n=200, seed=42):
    np.random.seed(seed)
    dates = pd.date_range(start='2000-01-01', periods=n, freq='Q')
    A = np.array([[0.5, 0.1, 0.05], [0.2, 0.6, 0.1], [0.1, 0.15, 0.5]])
    data = np.zeros((n, 3))
    for t in range(1, n):
        data[t] = A @ data[t - 1] + np.random.multivariate_normal(
            mean=[0, 0, 0], cov=[[1, 0.3, 0.2], [0.3, 1, 0.25], [0.2, 0.25, 1]])
    return pd.DataFrame(data, columns=['GDP_Growth', 'Inflation', 'Interest_Rate'], index=dates)


def generate_trending_data(n=200, seed=42):
    np.random.seed(seed)
    dates = pd.date_range(start='2000-01-01', periods=n, freq='Q')
    t = np.arange(n)
    gdp = 100 + 0.05 * t + 2 * np.sin(2 * np.pi * t / 4) + np.random.normal(0, 0.5, n)
    cpi = 50 + 0.03 * t + 1.5 * np.sin(2 * np.pi * t / 4 + 1) + np.random.normal(0, 0.3, n)
    ir = 5 + 0.01 * t + np.random.normal(0, 0.2, n)
    return pd.DataFrame({'GDP': gdp, 'CPI': cpi, 'Interest_Rate': ir}, index=dates)


def plot_series(df, title="Time Series Plot"):
    fig = go.Figure()
    colors = px.colors.qualitative.Set2
    for i, col in enumerate(df.columns):
        fig.add_trace(go.Scatter(x=df.index, y=df[col], name=col,
                                 line=dict(color=colors[i % len(colors)], width=2)))
    fig.update_layout(
        title=dict(text=title, font=dict(size=20, color='#1a365d')),
        plot_bgcolor='#ffffff', paper_bgcolor='#ffffff',
        xaxis=dict(showgrid=True, gridcolor='#e2e8f0', title='Date'),
        yaxis=dict(showgrid=True, gridcolor='#e2e8f0', title='Value'),
        legend=dict(bgcolor='rgba(255,255,255,0.9)', bordercolor='#cbd5e0', borderwidth=1),
        hovermode='x unified', height=400)
    return fig


def plot_irf(irf, var_names, periods=10):
    n = len(var_names)
    fig = make_subplots(rows=n, cols=n,
                        subplot_titles=[f"{var_names[i]} → {var_names[j]}" for i in range(n) for j in range(n)],
                        vertical_spacing=0.08, horizontal_spacing=0.08)
    colors = ['#3182ce', '#e53e3e', '#38a169']
    for i in range(n):
        for j in range(n):
            response = irf.irfs[:, i, j]
            lower = irf.irfs.lower[:, i, j] if hasattr(irf.irfs, 'lower') else None
            upper = irf.irfs.upper[:, i, j] if hasattr(irf.irfs, 'upper') else None
            fig.add_trace(go.Scatter(x=list(range(len(response))), y=response,
                                     mode='lines', line=dict(color=colors[0], width=2),
                                     showlegend=False), row=i + 1, col=j + 1)
            if lower is not None and upper is not None:
                fig.add_trace(go.Scatter(x=list(range(len(lower))), y=lower,
                                         mode='lines', line=dict(color=colors[1], width=1, dash='dash'),
                                         showlegend=False), row=i + 1, col=j + 1)
                fig.add_trace(go.Scatter(x=list(range(len(upper))), y=upper,
                                         mode='lines', line=dict(color=colors[1], width=1, dash='dash'),
                                         fill='tonexty', fillcolor='rgba(229,62,62,0.1)',
                                         showlegend=False), row=i + 1, col=j + 1)
            fig.add_hline(y=0, line_dash="dot", line_color="#718096", row=i + 1, col=j + 1)
    fig.update_layout(title=dict(text="Impulse Response Functions (95% CI)",
                                 font=dict(size=20, color='#1a365d')),
                      height=300 * n, plot_bgcolor='#ffffff', paper_bgcolor='#ffffff', showlegend=False)
    fig.update_xaxes(showgrid=True, gridcolor='#e2e8f0', title_text='Period')
    fig.update_yaxes(showgrid=True, gridcolor='#e2e8f0')
    return fig


def plot_fevd(fevd, var_names):
    fig = make_subplots(rows=len(var_names), cols=1,
                        subplot_titles=[f"FEVD for {v}" for v in var_names], vertical_spacing=0.1)
    colors = px.colors.qualitative.Set1
    periods = fevd.decomp.shape[0]
    for i, var in enumerate(var_names):
        for j, shock in enumerate(var_names):
            contrib = fevd.decomp[:, i, j] * 100
            fig.add_trace(go.Bar(x=list(range(periods)), y=contrib, name=f"{shock}",
                                 marker_color=colors[j % len(colors)],
                                 legendgroup=shock, showlegend=(i == 0)), row=i + 1, col=1)
    fig.update_layout(title=dict(text="Forecast Error Variance Decomposition (%)",
                                 font=dict(size=20, color='#1a365d')),
                      barmode='stack', height=300 * len(var_names),
                      plot_bgcolor='#ffffff', paper_bgcolor='#ffffff',
                      legend=dict(bgcolor='rgba(255,255,255,0.9)'))
    fig.update_xaxes(showgrid=True, gridcolor='#e2e8f0', title_text='Period')
    fig.update_yaxes(showgrid=True, gridcolor='#e2e8f0', title_text='Percentage (%)')
    return fig


def adf_test(series):
    result = adfuller(series.dropna(), autolag='AIC')
    return {
        'Test Statistic': result[0], 'p-value': result[1], 'Lags Used': result[2],
        'Observations': result[3], 'Critical Value 1%': result[4]['1%'],
        'Critical Value 5%': result[4]['5%'], 'Critical Value 10%': result[4]['10%'],
        'Stationary': result[1] < 0.05}


def kpss_test(series):
    result = kpss(series.dropna(), regression='c', nlags='auto')
    return {
        'Test Statistic': result[0], 'p-value': result[1], 'Lags Used': result[2],
        'Critical Value 1%': result[3]['1%'], 'Critical Value 5%': result[3]['5%'],
        'Critical Value 10%': result[3]['10%'], 'Stationary': result[1] > 0.05}


def auto_select_transform(series):
    try:
        if len(series.dropna()) < 10:
            return "None (Levels)"
        if adfuller(series.dropna(), autolag='AIC')[1] < 0.05:
            return "None (Levels)"
        diff1 = series.diff().dropna()
        if len(diff1) >= 10 and adfuller(diff1, autolag='AIC')[1] < 0.05:
            return "First Difference (d=1)"
        diff2 = series.diff().diff().dropna()
        if len(diff2) >= 10 and adfuller(diff2, autolag='AIC')[1] < 0.05:
            return "Second Difference (d=2)"
        return "First Difference (d=1)"
    except:
        return "First Difference (d=1)"


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/000000/combo-chart.png", width=80)
    st.title("VAR Analysis Suite")
    st.markdown("---")

    st.subheader("📁 Data Input")
    data_source = st.radio(
        "Choose data source:",
        ["Upload File", "Sample (Stationary)", "Sample (Trending/Seasonal)"]
    )

    df = None
    if data_source == "Upload File":
        uploaded_file = st.file_uploader("Upload CSV or Excel file",
                                         type=['csv', 'xlsx', 'xls'])
        if uploaded_file is not None:
            df = load_data(uploaded_file)
            if df is not None:
                st.success(f"✓ Loaded {len(df)} rows × {len(df.columns)} columns")
    elif data_source == "Sample (Stationary)":
        n_obs = st.slider("Number of observations", 100, 500, 200, 50)
        df = generate_sample_data(n=n_obs)
        st.success(f"✓ Generated {len(df)} stationary quarterly observations")
    else:
        n_obs = st.slider("Number of observations", 100, 500, 200, 50)
        df = generate_trending_data(n=n_obs)
        st.success(f"✓ Generated {len(df)} trending/seasonal observations")

    st.markdown("---")

    # Defaults so variables exist even before data is loaded
    selected_vars = []
    transform_mode = "Single method (apply to all variables)"
    transform_method = "None (Levels)"
    seasonal_period = None
    chosen_methods = {}
    seasonal_periods = {}
    max_lag = 4
    conf_level = 0.95

    if df is not None:
        st.subheader("⚙️ Model Configuration")

        date_col = None
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        for col in df.columns:
            if col not in numeric_cols:
                try:
                    pd.to_datetime(df[col])
                    date_col = col
                    break
                except:
                    pass

        if date_col:
            st.info(f"📅 Date column: **{date_col}**")
            df = df.set_index(pd.to_datetime(df[date_col])).drop(columns=[date_col])
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        selected_vars = st.multiselect(
            "Select variables for VAR:",
            numeric_cols,
            default=numeric_cols[:min(3, len(numeric_cols))],
            help="Select 2 or more variables"
        )

        st.markdown("---")
        st.subheader("🔧 Transformation Method")

        # ALWAYS VISIBLE transformation selection
        transform_mode = st.radio(
            "Transformation mode:",
            ["Single method (all variables)",
             "Per-variable selection",
             "Auto (per-variable)"],
            index=0,
            help="Choose how to apply transformations"
        )

        default_seasonal = 4

        if transform_mode == "Single method (all variables)":
            st.markdown("**📋 Transformation Methods** — choose one:")

            # Always show the selectbox of methods
            transform_method = st.selectbox(
                "Select transformation method:",
                list(TRANSFORMATION_METHODS.keys()),
                index=0,
                key="single_method_select",
                help="Pick one method to apply to all selected variables"
            )

            # Show description of chosen method
            method_info = TRANSFORMATION_METHODS[transform_method]
            st.markdown(f"""
            <div class="method-card">
            <b>{transform_method}</b><br>
            {method_info['description']}<br>
            <i>When:</i> {method_info['when_to_use']}
            </div>
            """, unsafe_allow_html=True)

            seasonal_period = None
            if method_info['requires_seasonal']:
                seasonal_period = st.number_input(
                    "Seasonal period (s):",
                    min_value=2, max_value=12, value=default_seasonal, step=1,
                    key="single_seasonal_p"
                )

            if method_info['requires_positive'] and len(selected_vars) > 0:
                neg_vars = [v for v in selected_vars if (df[v] <= 0).any()]
                if neg_vars:
                    st.warning(f"⚠️ Non-positive values in: {', '.join(neg_vars)} — a shift will be applied.")

            for v in selected_vars:
                chosen_methods[v] = transform_method
                seasonal_periods[v] = seasonal_period

        elif transform_mode == "Per-variable selection":
            st.markdown("**📋 Select a method for EACH variable:**")
            for v in selected_vars:
                st.markdown(f"**{v}**")
                m = st.selectbox(
                    f"Method for {v}:",
                    list(TRANSFORMATION_METHODS.keys()),
                    index=0,
                    key=f"method_{v}"
                )
                chosen_methods[v] = m
                info = TRANSFORMATION_METHODS[m]
                st.caption(f"→ {info['description']}")
                if info['requires_seasonal']:
                    seasonal_periods[v] = st.number_input(
                        f"Seasonal period for {v}:",
                        min_value=2, max_value=12, value=default_seasonal, step=1,
                        key=f"sp_{v}"
                    )
                else:
                    seasonal_periods[v] = None
                st.markdown("---")
            transform_method = "Per-variable"
            seasonal_period = None

        else:
            st.info("Each variable will be transformed automatically via ADF testing.")
            transform_method = "Auto"
            seasonal_period = None

        # Expandable catalog of all methods
        with st.expander("📚 View ALL Transformation Methods", expanded=False):
            for name, info in TRANSFORMATION_METHODS.items():
                st.markdown(f"""
                <div class="method-card">
                <b>{name}</b><br>
                {info['description']}<br>
                <i>Use when:</i> {info['when_to_use']}
                </div>
                """, unsafe_allow_html=True)

        st.markdown("---")
        max_lag = st.slider("Maximum lag order:", 1, 12, 4, 1)
        conf_level = st.selectbox("Confidence level:", [0.90, 0.95, 0.99], index=1,
                                  format_func=lambda x: f"{int(x * 100)}%")
    else:
        st.info("👆 Load data above to configure the model and choose a transformation method.")

# ============================================================
# MAIN CONTENT
# ============================================================
st.title("📊 Vector Autoregression (VAR) Model Analysis Suite")
st.markdown("""
<div class="custom-card">
<b>Welcome!</b> This suite lets you estimate VAR models, run diagnostics, test Granger causality, and forecast.
Use the sidebar to load data and <b>choose a transformation method</b>. 
<b>New to VAR? Open the 📘 Tutorial tab.</b>
</div>
""", unsafe_allow_html=True)

if df is None:
    st.info("👈 Please load data from the sidebar to begin analysis.")
    st.stop()

if len(selected_vars) < 2:
    st.warning("⚠️ Please select at least 2 variables in the sidebar for VAR analysis.")
    st.stop()

raw_data = df[selected_vars].copy().dropna()

# ============================================================
# APPLY TRANSFORMATION
# ============================================================
transform_meta = {}
transform_methods_used = {}
transformed_series = {}

if transform_mode == "Auto (per-variable)":
    for var in selected_vars:
        method = auto_select_transform(raw_data[var])
        ts, meta = apply_transform(raw_data[var], method, seasonal_period=4)
        transformed_series[var] = ts
        transform_meta[var] = meta
        transform_methods_used[var] = method
    st.success("✓ Auto-transformation applied per variable.")

elif transform_mode == "Per-variable selection":
    for var in selected_vars:
        method = chosen_methods[var]
        sp = seasonal_periods.get(var)
        ts, meta = apply_transform(raw_data[var], method, seasonal_period=sp)
        transformed_series[var] = ts
        transform_meta[var] = meta
        transform_methods_used[var] = method
    st.info("📈 Per-variable transformations applied.")

else:
    for var in selected_vars:
        ts, meta = apply_transform(raw_data[var], transform_method, seasonal_period=seasonal_period)
        transformed_series[var] = ts
        transform_meta[var] = meta
        transform_methods_used[var] = transform_method
    if transform_method != "None (Levels)":
        st.info(f"📈 Transformation applied to all variables: **{transform_method}**")

data = pd.DataFrame(transformed_series).dropna()

if len(data) < 10:
    st.error("⚠️ Too few observations after transformation. Reduce differencing order.")
    st.stop()

# ============================================================
# TABS  (Data Preview FIRST, Tutorial SECOND)
# ============================================================
tab_data, tab_tut, tab0, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📈 Data Preview",
    "📘 Tutorial",
    "🔄 Transformation Preview",
    "🔬 Stationarity Tests",
    "📊 VAR Estimation",
    "🔍 Diagnostics",
    "🎯 Granger Causality",
    "🔮 Forecasting"
])

# ============================================================
# TAB: DATA PREVIEW (FIRST TAB)
# ============================================================
with tab_data:
    st.header("📈 Data Preview")
    st.markdown("""
    <div class="custom-card">
    First, verify that your data loaded correctly. Check the <b>original</b> series below — 
    look for trends, seasonality, and outliers. This will guide your choice of transformation
    in the sidebar.
    </div>
    """, unsafe_allow_html=True)

    # Side-by-side: original data overview
    st.subheader("Original Series (before transformation)")
    st.plotly_chart(plot_series(raw_data, "Original Time Series"),
                    use_container_width=True)

    col1, col2 = st.columns([1, 1])
    with col1:
        st.subheader("Descriptive Statistics (Original)")
        st.dataframe(raw_data.describe().round(4), use_container_width=True)
    with col2:
        st.subheader("Data Preview (First 20 Rows)")
        st.dataframe(raw_data.head(20), use_container_width=True)

    st.subheader("Correlation Matrix (Original)")
    corr = raw_data.corr()
    fig_corr = px.imshow(corr, text_auto='.2f', aspect='auto',
                         color_continuous_scale='RdBu_r', zmin=-1, zmax=1)
    fig_corr.update_layout(plot_bgcolor='#ffffff', paper_bgcolor='#ffffff',
                           height=400, title_font=dict(size=18, color='#1a365d'))
    st.plotly_chart(fig_corr, use_container_width=True)

    st.subheader("Applied Transformation Summary")
    summary_rows = []
    for var in selected_vars:
        summary_rows.append({
            'Variable': var,
            'Method': transform_methods_used.get(var, transform_method),
            'N (original)': len(raw_data[var].dropna()),
            'N (transformed)': len(data[var].dropna()),
            'Mean (transformed)': f"{data[var].mean():.4f}",
            'Std (transformed)': f"{data[var].std():.4f}",
        })
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)

    st.info(
        "➡️ Next: visit the **Tutorial** tab for guidance, or the **Transformation Preview** tab to compare original vs transformed series.")

# ============================================================
# TAB: TUTORIAL
# ============================================================
with tab_tut:
    st.header("📘 Tutorial: How to Use This Application")
    st.markdown("""
    <div class="custom-card">
    <b>Welcome to the VAR Analysis Suite!</b> This tutorial walks you through the entire workflow — 
    from loading data to interpreting forecasts. Follow the steps in order.
    </div>
    """, unsafe_allow_html=True)

    st.subheader("🎯 What is a VAR Model?")
    st.markdown("""
    <div class="tutorial-step">
    <h4>Vector Autoregression (VAR)</h4>
    A VAR model captures the <b>joint dynamics of multiple time series</b>. Each variable is regressed 
    on its own lags <i>and</i> the lags of every other variable. For two variables y and x, a VAR(1) looks like:
    </div>
    """, unsafe_allow_html=True)
    st.markdown("""
    <div class="formula-box">
    y<sub>t</sub> = c<sub>1</sub> + a<sub>11</sub>·y<sub>t-1</sub> + a<sub>12</sub>·x<sub>t-1</sub> + ε<sub>1t</sub><br>
    x<sub>t</sub> = c<sub>2</sub> + a<sub>21</sub>·y<sub>t-1</sub> + a<sub>22</sub>·x<sub>t-1</sub> + ε<sub>2t</sub>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("""
    **Why use VAR?**
    - Allows **feedback** between variables
    - Captures **dynamic** relationships
    - Produces **impulse responses**, **variance decompositions**, and **forecasts**
    - Tests **Granger causality** system-wide
    """)

    st.subheader("🗺️ Recommended Workflow")
    st.markdown("""
    <div class="workflow-box">1️⃣ Load Data → 2️⃣ Select Variables → 3️⃣ Choose Transformation</div>
    <div style="text-align:center; font-size:1.3em; color:#3182ce;">↓</div>
    <div class="workflow-box">4️⃣ Data Preview → 5️⃣ Transformation Preview → 6️⃣ Stationarity Tests</div>
    <div style="text-align:center; font-size:1.3em; color:#3182ce;">↓</div>
    <div class="workflow-box">7️⃣ VAR Estimation → 8️⃣ Diagnostics → 9️⃣ Granger Causality → 🔟 Forecasting</div>
    """, unsafe_allow_html=True)

    st.subheader("📋 Step-by-Step Guide")

    st.markdown("""
    <div class="tutorial-step">
    <h4>Step 1 — Load Your Data (Sidebar)</h4>
    <ul>
        <li><b>"Upload File"</b> to load your own CSV/Excel</li>
        <li><b>"Sample (Stationary)"</b> for already-stationary data</li>
        <li><b>"Sample (Trending/Seasonal)"</b> to practise transformations</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="tutorial-step">
    <h4>Step 2 — Select Variables (Sidebar)</h4>
    <ul>
        <li>Pick at least <b>two numeric variables</b></li>
        <li>The date column is auto-detected</li>
        <li>Start with 2–3 variables for tractability</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="tutorial-step">
    <h4>Step 3 — Choose a Transformation Method (Sidebar)</h4>
    Three modes:
    <ul>
        <li><b>Single method</b> — one transformation applied to all variables</li>
        <li><b>Per-variable</b> — different transformations per variable</li>
        <li><b>Auto</b> — the app tests each series and picks the minimal fix</li>
    </ul>
    Expand <b>"📚 View ALL Transformation Methods"</b> in the sidebar to read when each is appropriate.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="tutorial-step">
    <h4>Step 4 — Data Preview (Tab)</h4>
    Verify your data loaded correctly — check for trends, seasonality, outliers.
    This guides your transformation choice.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="tutorial-step">
    <h4>Step 5 — Transformation Preview (Tab)</h4>
    Compare <b>original</b> vs <b>transformed</b> series. Good signs:
    <ul>
        <li>No visible trend</li>
        <li>Constant variance</li>
        <li>Mean close to zero</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="tutorial-step">
    <h4>Step 6 — Stationarity Tests (Tab)</h4>
    <ul>
        <li><b>ADF</b>: p &lt; 0.05 → stationary ✓</li>
        <li><b>KPSS</b>: p &gt; 0.05 → stationary ✓</li>
    </ul>
    If not both pass, revisit Step 3 and try a stronger transformation.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="tutorial-step">
    <h4>Step 7 — VAR Estimation (Tab)</h4>
    <ul>
        <li>Review lag selection criteria (AIC/BIC/HQIC/FPE)</li>
        <li>Check <b>stability</b> (all roots outside unit circle)</li>
        <li>Read coefficient matrices</li>
        <li>Interpret <b>IRFs</b> and <b>FEVD</b></li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="tutorial-step">
    <h4>Step 8 — Diagnostics (Tab)</h4>
    <ul>
        <li><b>Ljung–Box</b>: p &gt; 0.05 → no autocorrelation ✓</li>
        <li><b>Jarque–Bera</b>: normality of residuals</li>
        <li><b>ARCH</b>: p &gt; 0.05 → no heteroskedasticity ✓</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="tutorial-step">
    <h4>Step 9 — Granger Causality (Tab)</h4>
    X Granger-causes Y if past X improves Y's prediction. H₀: X does NOT Granger-cause Y.
    ⚠️ <b>Predictive</b>, not structural, causality.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="tutorial-step">
    <h4>Step 10 — Forecasting (Tab)</h4>
    <ul>
        <li>Set horizon</li>
        <li>Tick <b>"Back-transform to original scale"</b> to get interpretable forecasts</li>
        <li>Confidence bands widen with horizon</li>
        <li>Download CSV</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("🧭 Which Transformation Should I Use?")
    st.markdown("""
    <div class="tutorial-tip">
    <ol>
        <li>Series flat already → <b>None (Levels)</b></li>
        <li>Trending up/down → <b>First Difference (d=1)</b></li>
        <li>Funnel variance → <b>Log Difference (dlog)</b></li>
        <li>Seasonal cycles → <b>Seasonal Difference (D=1)</b></li>
        <li>Growth rates directly → <b>Percent Change</b></li>
        <li>Just rescale → <b>Standardize (Z-score)</b></li>
        <li>Still trending after d=1 → <b>Second Difference (d=2)</b></li>
    </ol>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("⚠️ Common Mistakes to Avoid")
    st.markdown("""
    <div class="tutorial-warning">
    <ul>
        <li><b>Ignoring stationarity</b> → spurious regression, exploding forecasts</li>
        <li><b>Too many lags</b> → overfitting, degrees of freedom wasted</li>
        <li><b>Too few observations</b> → keep n large relative to parameters</li>
        <li><b>Confusing correlation/causality</b> → Granger is predictive, not structural</li>
        <li><b>Ignoring diagnostics</b> → autocorrelated residuals invalidate SEs</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("📊 Quick Reference")
    st.markdown("""
    | Test | H₀ | Reject if | Interpretation |
    |------|-----|-----------|----------------|
    | **ADF** | Unit root | p < 0.05 | Stationary ✓ |
    | **KPSS** | Stationary | p < 0.05 | Non-stationary ✗ |
    | **Ljung–Box** | No autocorrelation | p < 0.05 | Residuals autocorrelated |
    | **Jarque–Bera** | Normal residuals | p < 0.05 | Non-normal |
    | **ARCH** | No ARCH | p < 0.05 | Heteroskedastic |
    | **Granger** | X ↛ Y | p < 0.05 | Predictive causality ✓ |
    """)

    st.subheader("📚 Suggested Reading")
    st.markdown("""
    - **Lütkepohl (2005)** — *New Introduction to Multiple Time Series Analysis*
    - **Hamilton (1994)** — *Time Series Analysis*, Ch. 10–11
    - **Enders (2014)** — *Applied Econometric Time Series*
    - **Stock & Watson (2001)** — *Vector Autoregressions* (JEP)
    - **Sims (1980)** — *Macroeconomics and Reality*
    """)

    st.subheader("✅ Pre-Analysis Checklist")
    for i, item in enumerate([
        "Data loaded and date column identified",
        "At least 2 numeric variables selected",
        "Transformation chosen and applied",
        "Transformation preview looks reasonable",
        "ADF rejects unit root (p < 0.05)",
        "KPSS fails to reject stationarity (p > 0.05)",
        "Enough observations",
        "Lag order selected",
        "Model stability confirmed",
        "Diagnostics checked"
    ]):
        st.checkbox(item, key=f"tut_check_{i}")

# ============================================================
# TAB: TRANSFORMATION PREVIEW
# ============================================================
with tab0:
    st.header("Transformation Preview")
    st.markdown("""
    <div class="custom-card">
    Compare the <b>original</b> vs <b>transformed</b> series. A good transformation should
    remove trend, stabilize variance, and produce a stationary-looking series.
    </div>
    """, unsafe_allow_html=True)

    summary_rows = []
    for var in selected_vars:
        summary_rows.append({
            'Variable': var,
            'Method': transform_methods_used.get(var, transform_method),
            'N (original)': len(raw_data[var].dropna()),
            'N (transformed)': len(data[var].dropna()),
            'Mean (transformed)': f"{data[var].mean():.4f}",
            'Std (transformed)': f"{data[var].std():.4f}",
        })
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)

    st.subheader("Original vs Transformed")
    for var in selected_vars:
        st.markdown(f"### {var}  —  *{transform_methods_used.get(var, transform_method)}*")
        fig = make_subplots(rows=1, cols=2,
                            subplot_titles=[f"Original: {var}", f"Transformed: {var}"],
                            horizontal_spacing=0.1)
        fig.add_trace(go.Scatter(x=raw_data.index, y=raw_data[var],
                                 mode='lines', line=dict(color='#718096', width=2),
                                 showlegend=False), row=1, col=1)
        fig.add_trace(go.Scatter(x=data.index, y=data[var],
                                 mode='lines', line=dict(color='#3182ce', width=2),
                                 showlegend=False), row=1, col=2)
        fig.add_hline(y=data[var].mean(), line_dash="dash",
                      line_color="#e53e3e", row=1, col=2)
        fig.update_layout(height=350, plot_bgcolor='#ffffff', paper_bgcolor='#ffffff',
                          margin=dict(l=20, r=20, t=60, b=20))
        fig.update_xaxes(showgrid=True, gridcolor='#e2e8f0')
        fig.update_yaxes(showgrid=True, gridcolor='#e2e8f0')
        st.plotly_chart(fig, use_container_width=True)

        try:
            adf_orig = adfuller(raw_data[var].dropna(), autolag='AIC')
            adf_trans = adfuller(data[var].dropna(), autolag='AIC')
            c1, c2 = st.columns(2)
            with c1:
                if adf_orig[1] < 0.05:
                    st.success(f"Original ADF p = {adf_orig[1]:.4f} (Stationary)")
                else:
                    st.warning(f"Original ADF p = {adf_orig[1]:.4f} (Non-stationary)")
            with c2:
                if adf_trans[1] < 0.05:
                    st.success(f"Transformed ADF p = {adf_trans[1]:.4f} (Stationary ✓)")
                else:
                    st.error(f"Transformed ADF p = {adf_trans[1]:.4f} (Still Non-stationary)")
        except:
            pass
        st.markdown("---")

# ============================================================
# TAB: STATIONARITY TESTS
# ============================================================
with tab2:
    st.header("Stationarity Tests (on Transformed Series)")
    st.markdown("""
    <div class="custom-card">
    <b>ADF test:</b> H₀ = unit root. Reject if p &lt; 0.05 → stationary.<br>
    <b>KPSS test:</b> H₀ = stationarity. Reject if p &lt; 0.05 → non-stationary.<br>
    Ideally, ADF rejects H₀ <i>and</i> KPSS fails to reject H₀.
    </div>
    """, unsafe_allow_html=True)
    for var in selected_vars:
        st.subheader(f"📌 {var}  —  *{transform_methods_used.get(var, transform_method)}*")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**ADF Test** (H₀: Unit Root)")
            adf_res = adf_test(data[var])
            adf_df = pd.DataFrame(adf_res, index=['Value']).T
            adf_df['Value'] = adf_df['Value'].apply(
                lambda x: f"{x:.4f}" if isinstance(x, float) else x)
            st.dataframe(adf_df, use_container_width=True)
            if adf_res['Stationary']:
                st.success("✓ Stationary (reject H₀)")
            else:
                st.error("✗ Non-stationary (fail to reject H₀)")
        with col2:
            st.markdown("**KPSS Test** (H₀: Stationary)")
            kpss_res = kpss_test(data[var])
            kpss_df = pd.DataFrame(kpss_res, index=['Value']).T
            kpss_df['Value'] = kpss_df['Value'].apply(
                lambda x: f"{x:.4f}" if isinstance(x, float) else x)
            st.dataframe(kpss_df, use_container_width=True)
            if kpss_res['Stationary']:
                st.success("✓ Stationary (fail to reject H₀)")
            else:
                st.error("✗ Non-stationary (reject H₀)")
        st.markdown("---")

# ============================================================
# TAB: VAR ESTIMATION
# ============================================================
with tab3:
    st.header("VAR Model Estimation")
    try:
        model = VAR(data)
        lag_order_results = model.select_order(maxlags=max_lag)

        st.subheader("Lag Order Selection")
        lag_df = pd.DataFrame({
            'AIC': lag_order_results.ics['aic'],
            'BIC': lag_order_results.ics['bic'],
            'HQIC': lag_order_results.ics['hqic'],
            'FPE': lag_order_results.ics['fpe']
        })
        lag_df.index.name = 'Lag'
        st.dataframe(lag_df.round(4), use_container_width=True)

        col1, col2, col3 = st.columns(3)
        col1.metric("AIC suggests", f"Lag {lag_order_results.aic}")
        col2.metric("BIC suggests", f"Lag {lag_order_results.bic}")
        col3.metric("HQIC suggests", f"Lag {lag_order_results.hqic}")

        selected_lag = st.slider("Select lag order for estimation:",
                                 1, max_lag, lag_order_results.aic, 1)
        var_result = model.fit(selected_lag)

        st.subheader("Estimation Results")
        st.text(str(var_result.summary()))

        st.subheader("Coefficient Matrices")
        for i in range(selected_lag):
            st.markdown(f"**Lag {i + 1} Coefficients:**")
            coef_df = pd.DataFrame(var_result.coefs[i],
                                   index=selected_vars, columns=selected_vars)
            st.dataframe(coef_df.round(4), use_container_width=True)

        st.session_state['var_result'] = var_result
        st.session_state['data'] = data
        st.session_state['raw_data'] = raw_data
        st.session_state['selected_vars'] = selected_vars
        st.session_state['selected_lag'] = selected_lag
        st.session_state['conf_level'] = conf_level
        st.session_state['transform_method'] = transform_method
        st.session_state['transform_methods_used'] = transform_methods_used
        st.session_state['transform_meta'] = transform_meta
        st.session_state['auto_transform'] = (transform_mode == "Auto (per-variable)")

        st.subheader("Stability Check")
        roots = var_result.roots
        is_stable = all(np.abs(roots) > 1)
        col1, col2 = st.columns(2)
        with col1:
            if is_stable:
                st.success("✓ VAR model is stable (all roots outside unit circle)")
            else:
                st.error("✗ VAR model is unstable (some roots inside unit circle)")
        with col2:
            st.metric("Max |root|", f"{np.max(np.abs(roots)):.4f}")

        fig_roots = go.Figure()
        theta = np.linspace(0, 2 * np.pi, 100)
        fig_roots.add_trace(go.Scatter(x=np.cos(theta), y=np.sin(theta),
                                       mode='lines', line=dict(color='#718096', dash='dash'),
                                       name='Unit Circle'))
        fig_roots.add_trace(go.Scatter(x=roots.real, y=roots.imag, mode='markers',
                                       marker=dict(size=10, color='#e53e3e'),
                                       name='Roots'))
        fig_roots.update_layout(
            title=dict(text="VAR Stability: Eigenvalue Roots",
                       font=dict(size=18, color='#1a365d')),
            xaxis_title="Real", yaxis_title="Imaginary",
            plot_bgcolor='#ffffff', paper_bgcolor='#ffffff', height=450,
            xaxis=dict(showgrid=True, gridcolor='#e2e8f0',
                       scaleanchor='y', scaleratio=1),
            yaxis=dict(showgrid=True, gridcolor='#e2e8f0'))
        st.plotly_chart(fig_roots, use_container_width=True)

        st.subheader("Impulse Response Functions")
        irf_periods = st.slider("IRF horizon (periods):", 5, 30, 10, 1)
        irf = var_result.irf(irf_periods)
        st.plotly_chart(plot_irf(irf, selected_vars), use_container_width=True)

        st.subheader("Forecast Error Variance Decomposition")
        fevd = var_result.fevd(irf_periods)
        st.plotly_chart(plot_fevd(fevd, selected_vars), use_container_width=True)

    except Exception as e:
        st.error(f"Error in VAR estimation: {str(e)}")
        st.info("Try: (1) ensuring data is stationary, (2) reducing lag order, or (3) checking for missing values.")

# ============================================================
# TAB: DIAGNOSTICS
# ============================================================
with tab4:
    st.header("Model Diagnostics")
    if 'var_result' not in st.session_state:
        st.warning("⚠️ Please estimate the VAR model first in the 'VAR Estimation' tab.")
    else:
        var_result = st.session_state['var_result']
        resid_raw = var_result.resid
        if isinstance(resid_raw, pd.DataFrame):
            resid_matrix = resid_raw.to_numpy()
        else:
            resid_matrix = np.asarray(resid_raw)

        st.subheader("1️⃣ Residual Autocorrelation (Portmanteau Test)")
        try:
            for lag_test in [5, 10, 15]:
                if lag_test < len(resid_matrix):
                    lb = acorr_ljungbox(resid_matrix, lags=[lag_test], return_df=True)
                    p_val = lb['lb_pvalue'].values[0]
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        st.markdown(f"**Ljung-Box Q test (lag={lag_test}):**")
                    with col2:
                        if p_val > 0.05:
                            st.success(f"p = {p_val:.4f} ✓")
                        else:
                            st.warning(f"p = {p_val:.4f} ⚠️")
        except Exception as e:
            st.warning(f"Could not compute Ljung-Box test: {e}")

        st.subheader("2️⃣ Residual Normality (Jarque-Bera Test)")
        try:
            for i, var in enumerate(st.session_state['selected_vars']):
                resid = resid_matrix[:, i]
                jb_stat, jb_pval = sp_stats.jarque_bera(resid)
                col1, col2, col3 = st.columns([2, 2, 1])
                with col1:
                    st.markdown(f"**{var}:**")
                with col2:
                    st.markdown(f"JB stat = {jb_stat:.4f}, p-value = {jb_pval:.4f}")
                with col3:
                    if jb_pval > 0.05:
                        st.success("✓ Normal")
                    else:
                        st.warning("⚠️ Non-normal")
        except Exception as e:
            st.warning(f"Could not compute JB test: {e}")

        st.subheader("3️⃣ Residual Heteroskedasticity (ARCH Test)")
        try:
            from statsmodels.stats.diagnostic import het_arch

            for i, var in enumerate(st.session_state['selected_vars']):
                resid = resid_matrix[:, i]
                arch_stat, arch_pval, _, _ = het_arch(resid, nlags=4)
                col1, col2, col3 = st.columns([2, 2, 1])
                with col1:
                    st.markdown(f"**{var}:**")
                with col2:
                    st.markdown(f"ARCH stat = {arch_stat:.4f}, p-value = {arch_pval:.4f}")
                with col3:
                    if arch_pval > 0.05:
                        st.success("✓ No ARCH")
                    else:
                        st.warning("⚠️ ARCH effects")
        except Exception as e:
            st.warning(f"Could not compute ARCH test: {e}")

        st.subheader("4️⃣ Residual Diagnostics Plots")
        for i, var in enumerate(st.session_state['selected_vars']):
            st.markdown(f"**{var} Residuals**")
            fig = make_subplots(rows=1, cols=2,
                                subplot_titles=["Residuals over Time", "Q-Q Plot"])
            resid = resid_matrix[:, i]
            fig.add_trace(go.Scatter(x=st.session_state['data'].index, y=resid,
                                     mode='lines', line=dict(color='#3182ce', width=1.5),
                                     showlegend=False), row=1, col=1)
            fig.add_hline(y=0, line_dash="dot", line_color="#718096", row=1, col=1)
            (osm, osr), (slope, intercept, r) = sp_stats.probplot(resid, dist="norm")
            fig.add_trace(go.Scatter(x=osm, y=osr, mode='markers',
                                     marker=dict(color='#3182ce', size=6),
                                     showlegend=False), row=1, col=2)
            fig.add_trace(go.Scatter(x=osm, y=slope * osm + intercept,
                                     mode='lines', line=dict(color='#e53e3e', width=2),
                                     showlegend=False), row=1, col=2)
            fig.update_layout(height=350, plot_bgcolor='#ffffff', paper_bgcolor='#ffffff',
                              margin=dict(l=20, r=20, t=40, b=20))
            fig.update_xaxes(showgrid=True, gridcolor='#e2e8f0')
            fig.update_yaxes(showgrid=True, gridcolor='#e2e8f0')
            st.plotly_chart(fig, use_container_width=True)

# ============================================================
# TAB: GRANGER CAUSALITY
# ============================================================
with tab5:
    st.header("Granger Causality Tests")
    st.markdown("""
    <div class="custom-card">
    <b>Granger Causality:</b> X "Granger-causes" Y if past values of X help predict Y
    beyond what past values of Y alone can predict. H₀: X does NOT Granger-cause Y.
    </div>
    """, unsafe_allow_html=True)
    if 'var_result' not in st.session_state:
        st.warning("⚠️ Please estimate the VAR model first in the 'VAR Estimation' tab.")
    else:
        data_curr = st.session_state['data']
        variables = st.session_state['selected_vars']
        lag = st.session_state['selected_lag']
        results = []
        for cause in variables:
            for effect in variables:
                if cause == effect:
                    continue
                try:
                    test_data = data_curr[[effect, cause]].dropna()
                    gc_result = grangercausalitytests(test_data, maxlag=lag, verbose=False)
                    f_stat = gc_result[lag][0]['ssr_ftest'][0]
                    p_val = gc_result[lag][0]['ssr_ftest'][1]
                    results.append({
                        'Direction': f"{cause} → {effect}",
                        'Causing': cause, 'Effect': effect,
                        'F-Statistic': f_stat, 'p-value': p_val,
                        'Significant (5%)': '✓ Yes' if p_val < 0.05 else '✗ No'
                    })
                except Exception as e:
                    results.append({
                        'Direction': f"{cause} → {effect}",
                        'Causing': cause, 'Effect': effect,
                        'F-Statistic': np.nan, 'p-value': np.nan,
                        'Significant (5%)': f'Error: {str(e)[:30]}'
                    })
        if results:
            results_df = pd.DataFrame(results)
            st.dataframe(results_df.round(4), use_container_width=True)
            st.subheader("Granger Causality Heatmap (p-values)")
            pval_matrix = pd.DataFrame(
                np.ones((len(variables), len(variables))),
                index=variables, columns=variables)
            for r in results:
                if not np.isnan(r['p-value']):
                    pval_matrix.loc[r['Causing'], r['Effect']] = r['p-value']
            fig_gc = px.imshow(pval_matrix, text_auto='.3f', aspect='auto',
                               color_continuous_scale='RdYlGn', zmin=0, zmax=0.1)
            fig_gc.update_layout(plot_bgcolor='#ffffff', paper_bgcolor='#ffffff',
                                 title_font=dict(size=18, color='#1a365d'),
                                 xaxis_title="Effect (Y)", yaxis_title="Cause (X)",
                                 coloraxis_colorbar=dict(title="p-value"))
            st.plotly_chart(fig_gc, use_container_width=True)
            n_significant = sum(1 for r in results
                                if not np.isnan(r['p-value']) and r['p-value'] < 0.05)
            st.info(f"Found **{n_significant}** significant Granger causality relationship(s) at 5% level.")

# ============================================================
# TAB: FORECASTING
# ============================================================
with tab6:
    st.header("VAR Forecasting")
    if 'var_result' not in st.session_state:
        st.warning("⚠️ Please estimate the VAR model first in the 'VAR Estimation' tab.")
    else:
        var_result = st.session_state['var_result']
        data_curr = st.session_state['data']
        variables = st.session_state['selected_vars']
        conf = st.session_state['conf_level']
        method_used = st.session_state.get('transform_method', 'None (Levels)')
        methods_per_var = st.session_state.get('transform_methods_used', {})
        meta_all = st.session_state.get('transform_meta', {})
        raw_curr = st.session_state.get('raw_data', data_curr)

        st.subheader("Forecast Configuration")
        col1, col2 = st.columns(2)
        with col1:
            n_periods = st.slider("Forecast horizon (periods):", 1, 40, 12, 1)
        with col2:
            show_original = st.checkbox("Back-transform to original scale", value=True,
                                        help="Invert the transformation to show forecasts in original units")

        try:
            lag_order = var_result.k_ar
            forecast_iv = var_result.forecast_interval(
                data_curr.values[-lag_order:], steps=n_periods, alpha=1 - conf)
            fc_mean, fc_lower, fc_upper = forecast_iv

            last_date = data_curr.index[-1]
            try:
                freq = pd.infer_freq(data_curr.index)
                if freq is None:
                    freq = 'Q'
                fc_index = pd.date_range(start=last_date, periods=n_periods + 1, freq=freq)[1:]
            except:
                fc_index = pd.RangeIndex(start=len(data_curr), stop=len(data_curr) + n_periods)

            fc_df_trans = pd.DataFrame(fc_mean, index=fc_index, columns=variables)

            if show_original:
                fc_df_orig = pd.DataFrame(index=fc_index, columns=variables, dtype=float)
                fc_df_orig_low = pd.DataFrame(index=fc_index, columns=variables, dtype=float)
                fc_df_orig_up = pd.DataFrame(index=fc_index, columns=variables, dtype=float)
                for i, var in enumerate(variables):
                    var_method = methods_per_var.get(var, method_used)
                    var_meta = meta_all.get(var, {})
                    orig_series = raw_curr[var].dropna()
                    fc_orig = inverse_transform(fc_df_trans[var], var_method, orig_series, var_meta)
                    fc_df_orig[var] = fc_orig.values
                    try:
                        low_orig = inverse_transform(pd.Series(fc_lower[:, i], index=fc_index),
                                                     var_method, orig_series, var_meta)
                        up_orig = inverse_transform(pd.Series(fc_upper[:, i], index=fc_index),
                                                    var_method, orig_series, var_meta)
                        fc_df_orig_low[var] = low_orig.values
                        fc_df_orig_up[var] = up_orig.values
                    except:
                        fc_df_orig_low[var] = np.nan
                        fc_df_orig_up[var] = np.nan
                display_fc = fc_df_orig
                plot_scale_label = "Original Scale"
            else:
                display_fc = fc_df_trans
                plot_scale_label = "Transformed Scale"

            st.subheader(f"Forecast (Next {n_periods} periods) — {plot_scale_label}")
            fig = make_subplots(rows=len(variables), cols=1,
                                subplot_titles=variables, vertical_spacing=0.1)
            colors = ['#3182ce', '#e53e3e', '#38a169']
            for i, var in enumerate(variables):
                hist_series = raw_curr[var] if show_original else data_curr[var]
                hist_label = 'Actual' if show_original else 'Transformed'
                fig.add_trace(go.Scatter(x=hist_series.index, y=hist_series,
                                         name=f'{var} ({hist_label})',
                                         line=dict(color=colors[0], width=2),
                                         legendgroup=var, showlegend=True),
                              row=i + 1, col=1)
                fig.add_trace(go.Scatter(x=display_fc.index, y=display_fc[var],
                                         name=f'{var} (Forecast)',
                                         line=dict(color=colors[1], width=2, dash='dash'),
                                         legendgroup=var, showlegend=True),
                              row=i + 1, col=1)
                if show_original:
                    low_col, up_col = fc_df_orig_low[var], fc_df_orig_up[var]
                else:
                    low_col = pd.Series(fc_lower[:, i], index=fc_index)
                    up_col = pd.Series(fc_upper[:, i], index=fc_index)
                if not low_col.isna().all():
                    fig.add_trace(go.Scatter(x=fc_index, y=up_col, mode='lines',
                                             line=dict(color=colors[1], width=1, dash='dot'),
                                             showlegend=False), row=i + 1, col=1)
                    fig.add_trace(go.Scatter(x=fc_index, y=low_col, mode='lines',
                                             line=dict(color=colors[1], width=1, dash='dot'),
                                             fill='tonexty', fillcolor='rgba(229,62,62,0.15)',
                                             showlegend=False), row=i + 1, col=1)
            fig.update_layout(
                title=dict(text=f"VAR Forecast — {plot_scale_label}",
                           font=dict(size=20, color='#1a365d')),
                height=300 * len(variables),
                plot_bgcolor='#ffffff', paper_bgcolor='#ffffff',
                hovermode='x unified',
                legend=dict(bgcolor='rgba(255,255,255,0.9)'))
            fig.update_xaxes(showgrid=True, gridcolor='#e2e8f0')
            fig.update_yaxes(showgrid=True, gridcolor='#e2e8f0')
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("Forecast Values")
            st.dataframe(display_fc.round(4), use_container_width=True)
            csv = display_fc.to_csv().encode('utf-8')
            st.download_button(label="📥 Download Forecast (CSV)", data=csv,
                               file_name="var_forecast.csv", mime="text/csv")

            st.markdown(f"""
            <div class="custom-card">
            <b>Model:</b> VAR({lag_order})<br>
            <b>Variables:</b> {', '.join(variables)}<br>
            <b>Forecast horizon:</b> {n_periods} periods<br>
            <b>Confidence level:</b> {int(conf * 100)}%<br>
            <b>Scale:</b> {plot_scale_label}<br>
            <i>Note:</i> Confidence bands widen with horizon. Back-transformed CIs are approximate.
            </div>
            """, unsafe_allow_html=True)
        except Exception as e:
            st.error(f"Forecasting error: {str(e)}")

# ============================================================
# FOOTER
# ============================================================
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #4a5568; padding: 20px;">
    <p><b>VAR Analysis Suite</b> | Built with Streamlit, Statsmodels & Plotly</p>
    <p style="font-size: 0.9em;">For educational purposes | © 2024 Econometrics Teaching Tool</p>
</div>
""", unsafe_allow_html=True)