"""
ARIMA Modeling Studio
An interactive econometrics teaching tool
Author: Econometrics Professor
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.gofplots import qqplot
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ARIMA Modeling Studio",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# AESTHETICS — LIGHT BACKGROUND, HIGH NUMERIC CONTRAST
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=Playfair+Display:wght@700&display=swap');

    /* Soft light background so numbers pop */
    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #eef2f6 55%, #e8eef4 100%);
        background-attachment: fixed;
        font-family: 'Inter', sans-serif;
        color: #10202b;
    }

    /* Sidebar — slightly tinted white with a crisp border */
    section[data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid #dbe4ec;
        box-shadow: 2px 0 14px rgba(16,32,43,0.06);
    }
    section[data-testid="stSidebar"] * { color: #10202b !important; }

    /* Headings */
    h1, h2, h3 { color: #0b1a24 !important; font-family: 'Playfair Display', serif; }
    h1 { font-size: 2.6rem !important; letter-spacing: 0.5px; }
    h2 { border-bottom: 2px solid #b7d3e8; padding-bottom: 6px; }

    /* Body text */
    p, li, label, span, div { color: #10202b; }

    /* Metric cards — white with strong border, dark numbers */
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #d7e2ec;
        border-left: 4px solid #0083b0;
        border-radius: 12px;
        padding: 14px;
        box-shadow: 0 4px 14px rgba(16,32,43,0.07);
    }
    div[data-testid="stMetricLabel"] { color: #43657a !important; }
    div[data-testid="stMetricValue"] { color: #08141c !important; font-weight: 700 !important; }

    /* Buttons */
    .stButton>button {
        background: linear-gradient(90deg, #00a3c9 0%, #0079a5 100%);
        color: #ffffff; border: none; border-radius: 10px;
        padding: 0.55em 1.4em; font-weight: 600;
        transition: all 0.25s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 18px rgba(0,163,201,0.35);
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] { gap: 8px; border-bottom: 1px solid #dbe4ec; }
    .stTabs [data-baseweb="tab"] {
        background: #ffffff;
        border: 1px solid #e2eaf1;
        border-bottom: none;
        border-radius: 10px 10px 0 0;
        padding: 8px 18px;
        color: #33566b;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background: #e8f4fa;
        border-bottom: 2px solid #0083b0;
        color: #0b1a24;
    }

    /* Dataframes — force dark text on light rows */
    .stDataFrame { background: #ffffff; border-radius: 10px; border: 1px solid #e2eaf1; }

    /* Alert boxes */
    div[data-testid="stAlert"] { border-radius: 12px; }

    /* Expanders */
    details {
        background: #ffffff;
        border: 1px solid #e2eaf1;
        border-radius: 10px;
        padding: 6px 12px;
    }
    details summary { color: #10202b; font-weight: 600; }

    /* Text / code blocks — dark on white */
    code, pre, .stMarkdown code {
        background: #eef4f8 !important;
        color: #03314a !important;
        border-radius: 6px;
        padding: 2px 6px;
    }
    pre { padding: 12px !important; border: 1px solid #dbe4ec; }

    /* --- TUTORIAL CARDS --- */
    .tutorial-card {
        background: #ffffff;
        border: 1px solid #dbe4ec;
        border-left: 5px solid #0083b0;
        border-radius: 14px;
        padding: 18px 22px;
        margin: 12px 0;
        box-shadow: 0 4px 16px rgba(16,32,43,0.06);
    }
    .tutorial-card h3 { margin-top: 0; color: #0b1a24 !important; }
    .tutorial-card p, .tutorial-card li, .tutorial-card td, .tutorial-card th {
        color: #1c3546 !important;
    }
    .tutorial-step {
        display: inline-block;
        background: linear-gradient(90deg, #00a3c9, #0079a5);
        color: #ffffff !important;
        font-weight: 700;
        border-radius: 50%;
        width: 34px; height: 34px;
        line-height: 34px;
        text-align: center;
        margin-right: 10px;
    }
    .tutorial-formula {
        background: #eaf6fc;
        border-left: 4px solid #0083b0;
        padding: 10px 16px;
        border-radius: 8px;
        font-family: 'Courier New', monospace;
        font-size: 1.02rem;
        color: #03314a;
        margin: 10px 0;
    }

    /* Footer */
    .footer {
        margin-top: 3rem; padding: 1rem;
        text-align: center; font-size: 0.85rem;
        color: #5b7688;
        border-top: 1px solid #dbe4ec;
    }

    /* Scrollbar (subtle) */
    ::-webkit-scrollbar { width: 10px; height: 10px; }
    ::-webkit-scrollbar-thumb { background: #c4d4e0; border-radius: 6px; }
    ::-webkit-scrollbar-track { background: transparent; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# SESSION STATE
# ---------------------------------------------------------------------------
if "series" not in st.session_state:
    st.session_state.series = None
if "series_name" not in st.session_state:
    st.session_state.series_name = None

# ---------------------------------------------------------------------------
# UTILITY FUNCTIONS
# ---------------------------------------------------------------------------
def synth_series(kind: str, n: int = 200, seed: int = 42) -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2000-01-01", periods=n, freq="ME")
    e = rng.normal(0, 1, n)
    if kind == "Random Walk":
        y = np.cumsum(e)
    elif kind == "AR(1)":
        y = np.zeros(n)
        for t in range(1, n):
            y[t] = 0.7 * y[t - 1] + e[t]
    elif kind == "AR(2)":
        y = np.zeros(n)
        for t in range(2, n):
            y[t] = 0.5 * y[t - 1] + 0.3 * y[t - 2] + e[t]
    elif kind == "MA(1)":
        y = np.zeros(n)
        for t in range(1, n):
            y[t] = e[t] + 0.6 * e[t - 1]
    elif kind == "ARMA(1,1)":
        y = np.zeros(n)
        for t in range(1, n):
            y[t] = 0.6 * y[t - 1] + e[t] + 0.4 * e[t - 1]
    elif kind == "Trend + Noise":
        y = 0.5 * np.arange(n) + e * 3
    elif kind == "Seasonal":
        y = 10 + 3 * np.sin(2 * np.pi * np.arange(n) / 12) + e
    else:
        y = e
    return pd.Series(y, index=idx, name=kind)


def fig_to_light(fig, ax_list=None):
    """Apply a clean light theme to a matplotlib figure.

    Uses `ax_list is not None` to avoid the ambiguous truth-value error
    when ax_list is a numpy array of Axes.
    """
    fig.patch.set_facecolor("#ffffff")
    axes = ax_list if ax_list is not None else list(fig.axes)
    for ax in axes:
        ax.set_facecolor("#fbfdff")
        ax.tick_params(colors="#1c3546", labelsize=9)
        ax.xaxis.label.set_color("#1c3546")
        ax.yaxis.label.set_color("#1c3546")
        ax.title.set_color("#0b1a24")
        for spine in ax.spines.values():
            spine.set_color("#c9d8e4")
        ax.grid(alpha=0.45, linestyle="--", color="#c9d8e4")
    return fig


def plot_series(s, title="Time Series"):
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.plot(s.index, s.values, color="#0079a5", linewidth=1.7)
    ax.fill_between(s.index, s.values, s.values.min(),
                    color="#00a3c9", alpha=0.14)
    ax.set_title(title, fontsize=13, fontweight="bold")
    fig_to_light(fig, [ax])
    fig.tight_layout()
    return fig


def plot_correlogram(s, nlags=30):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
    plot_acf(s.dropna(), lags=nlags, ax=axes[0], color="#0079a5")
    plot_pacf(s.dropna(), lags=nlags, ax=axes[1], method="ywm", color="#d1495b")
    axes[0].set_title("Autocorrelation (ACF)", fontweight="bold")
    axes[1].set_title("Partial Autocorrelation (PACF)", fontweight="bold")
    # Keep reference lines visible on the light background
    for ax in axes:
        for ln in ax.lines:
            ln.set_color("#1c3546")
    fig_to_light(fig, axes)
    fig.tight_layout()
    return fig


def adf_test(s):
    s = s.dropna()
    r = adfuller(s, autolag="AIC")
    return dict(
        statistic=r[0], pvalue=r[1], lags=r[2], n_obs=r[3],
        critical=r[4],
        conclusion=("Stationary" if r[1] < 0.05 else "Non-stationary"),
    )


def kpss_test(s):
    s = s.dropna()
    r = kpss(s, regression="c", nlags="auto")
    return dict(
        statistic=r[0], pvalue=r[1], lags=r[2],
        critical=r[3],
        conclusion=("Stationary" if r[1] >= 0.05 else "Non-stationary"),
    )


# ---------------------------------------------------------------------------
# SIDEBAR — DATA LOADING
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 📥 Data Input")
    data_source = st.radio(
        "Choose a data source:",
        ["Synthetic (demo)", "Upload CSV"],
        label_visibility="collapsed",
    )

    if data_source == "Synthetic (demo)":
        kind = st.selectbox(
            "Process",
            ["Random Walk", "AR(1)", "AR(2)", "MA(1)", "ARMA(1,1)",
             "Trend + Noise", "Seasonal", "White Noise"],
        )
        n = st.slider("Sample size", 50, 1000, 250, 10)
        if st.button("🔄 Load / Refresh series"):
            st.session_state.series = synth_series(kind, n)
            st.session_state.series_name = kind
        if st.session_state.series is None:
            st.session_state.series = synth_series(kind, n)
            st.session_state.series_name = kind
    else:
        up = st.file_uploader("Upload a CSV file", type=["csv"])
        if up is not None:
            try:
                df = pd.read_csv(up)
                st.dataframe(df.head(), use_container_width=True)
                col = st.selectbox("Column with observations", df.columns)
                date_col = st.selectbox(
                    "Optional date column", ["<none>"] + list(df.columns)
                )
                if date_col != "<none>":
                    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
                    df = df.dropna(subset=[date_col]).set_index(date_col).sort_index()
                    ser = pd.to_numeric(df[col], errors="coerce").dropna()
                    ser.index = pd.DatetimeIndex(ser.index)
                    freq = st.selectbox(
                        "Frequency", ["ME", "QE", "W", "D", "YE"], index=0
                    )
                    ser = ser.asfreq(freq)
                else:
                    ser = pd.to_numeric(df[col], errors="coerce").dropna()
                    ser.index = pd.RangeIndex(len(ser))
                if st.button("✅ Use this series"):
                    st.session_state.series = ser
                    st.session_state.series_name = col
                    st.success("Series loaded!")
            except Exception as e:
                st.error(f"Error reading file: {e}")

    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.caption(
        "An interactive teaching tool for the Box–Jenkins methodology: "
        "Identification → Estimation → Diagnostic Checking → Forecasting."
    )

# ---------------------------------------------------------------------------
# MAIN HEADER
# ---------------------------------------------------------------------------
st.markdown(
    "<h1 style='text-align:center;'>📈 ARIMA Modeling Studio</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='text-align:center; color:#33566b; font-size:1.05rem; margin-top:-10px;'>"
    "An interactive laboratory for the Box–Jenkins methodology</p>",
    unsafe_allow_html=True,
)
st.markdown("---")

ser = st.session_state.series
sname = st.session_state.series_name

# ---------------------------------------------------------------------------
# TABS
# ---------------------------------------------------------------------------
tabs = st.tabs([
    "📖 Tutorial",
    "📊 Identification",
    "⚙️ Estimation",
    "🩺 Diagnostics",
    "🔮 Forecasting",
])

# ===========================================================================
# TAB 0 — TUTORIAL
# ===========================================================================
with tabs[0]:
    st.header("📖 Tutorial: The Box–Jenkins Methodology")

    st.markdown(
        """
        <div class="tutorial-card">
        <p style="font-size:1.05rem; margin-bottom:0;">
        The <b>Box–Jenkins methodology</b> is a systematic approach to building
        ARIMA models for time series. It proceeds in <b>four iterative stages</b>:
        model <i>identification</i>, <i>estimation</i>, <i>diagnostic checking</i>,
        and <i>forecasting</i>. If diagnostics fail, you return to identification
        and refine the model. Use the tabs above in order — they mirror this workflow.
        </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("🔑 What is an ARIMA model?")
    st.markdown(
        """
An **ARIMA(p, d, q)** model combines three components:

- **AR(p) — Autoregressive**: the current value depends on its own past *p* values.
- **I(d) — Integrated**: the series is differenced *d* times to achieve stationarity.
- **MA(q) — Moving Average**: the current value depends on past *q* forecast errors.
        """
    )
    st.markdown(
        '<div class="tutorial-formula">'
        'y<sub>t</sub> = c + φ<sub>1</sub>y<sub>t−1</sub> + … + φ<sub>p</sub>y<sub>t−p</sub>'
        ' + ε<sub>t</sub> + θ<sub>1</sub>ε<sub>t−1</sub> + … + θ<sub>q</sub>ε<sub>t−q</sub>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        """
where *y* is the (differenced) series, *φ* are AR coefficients,
*θ* are MA coefficients, and *ε* is white noise.
        """
    )

    st.subheader("🧭 Stage 1 — Identification")

    st.markdown(
        """
        <div class="tutorial-card">
        <h3><span class="tutorial-step">1</span>Check stationarity</h3>
        <p>A stationary series has constant mean, variance and autocovariance over time.
        ARIMA requires it. Run <b>ADF</b> (H₀: unit root) and <b>KPSS</b> (H₀: stationarity)
        tests on the level series.</p>
        <ul>
          <li><b>ADF:</b> small p-value (&lt; 0.05) → stationary ✔</li>
          <li><b>KPSS:</b> large p-value (&gt; 0.05) → stationary ✔</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="tutorial-card">
        <h3><span class="tutorial-step">2</span>Choose <i>d</i> by differencing</h3>
        <p>If the series is non-stationary, difference it. Repeat until ADF rejects.
        Most economic series need <b>d = 1</b>. Never difference more than twice.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="tutorial-card">
        <h3><span class="tutorial-step">3</span>Read the ACF &amp; PACF</h3>
        <p>Use the correlograms of the <i>differenced</i> series to propose <i>p</i> and <i>q</i>:</p>
        <table style="width:100%; border-collapse:collapse; margin-top:6px;">
          <tr style="border-bottom:1px solid #dbe4ec;">
            <th style="text-align:left; padding:6px; color:#0079a5;">Pattern</th>
            <th style="text-align:left; padding:6px; color:#0079a5;">Suggests</th>
          </tr>
          <tr><td style="padding:6px;">ACF decays, PACF cuts after lag p</td><td><b>AR(p)</b></td></tr>
          <tr><td style="padding:6px;">ACF cuts after lag q, PACF decays</td><td><b>MA(q)</b></td></tr>
          <tr><td style="padding:6px;">Both tail off gradually</td><td><b>ARMA(p,q)</b></td></tr>
          <tr><td style="padding:6px;">Slow, near-linear ACF decay</td><td>Non-stationary → increase <i>d</i></td></tr>
          <tr><td style="padding:6px;">Spikes at lags 12, 24…</td><td>Seasonal — consider SARIMA</td></tr>
        </table>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("⚙️ Stage 2 — Estimation")
    st.markdown(
        """
        <div class="tutorial-card">
        <h3><span class="tutorial-step">4</span>Estimate the model</h3>
        <p>Fit ARIMA(p,d,q) by <b>maximum likelihood</b>. Evaluate the output:</p>
        <ul>
          <li><b>Coefficients</b> — signs and sizes should make economic sense.</li>
          <li><b>Standard errors / p-values</b> — significant coefficients are desirable.</li>
          <li><b>AIC / BIC</b> — lower is better. Compare <i>competing</i> models on the same sample.</li>
          <li><b>σ² (innovation variance)</b> — the unexplained noise level.</li>
        </ul>
        <p style="margin-bottom:0;">Rule of thumb: <b>AIC</b> favours larger models,
        <b>BIC</b> penalises complexity more — prefer BIC when parsimony matters.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("🩺 Stage 3 — Diagnostic Checking")
    st.markdown(
        """
        <div class="tutorial-card">
        <h3><span class="tutorial-step">5</span>Are the residuals white noise?</h3>
        <p>A correctly specified model leaves residuals that are <b>uncorrelated, homoscedastic,
        and normal</b>. Test all three:</p>
        <ul>
          <li><b>Residual ACF</b> — all spikes should fall inside the confidence band.</li>
          <li><b>Ljung–Box test</b> — H₀: no autocorrelation. Want <b>p &gt; 0.05</b>.</li>
          <li><b>Jarque–Bera test</b> — H₀: normality. Want <b>p &gt; 0.05</b>.</li>
          <li><b>Q–Q plot</b> — points should lie on the 45° line.</li>
        </ul>
        <p style="margin-bottom:0;">If any test fails, <b>return to identification</b> and
        try a different (p,q) or add a seasonal term.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("🔮 Stage 4 — Forecasting")
    st.markdown(
        """
        <div class="tutorial-card">
        <h3><span class="tutorial-step">6</span>Forecast and report uncertainty</h3>
        <p>Produce point forecasts <i>with</i> 95% prediction intervals.
        Intervals widen with horizon because uncertainty compounds. For a
        differenced series (d ≥ 1), forecasts converge toward a linear trend
        and intervals fan out indefinitely.</p>
        <p style="margin-bottom:0;"><b>Never</b> present a point forecast without its interval —
        a forecast without uncertainty is a half-truth in applied economics.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.subheader("📚 Key formulae at a glance")

    with st.expander("AR(1) model"):
        st.markdown(
            "$$y_t = c + \\phi_1 y_{t-1} + \\varepsilon_t, \\quad |\\phi_1| < 1$$"
            "\n\nStationary when |φ₁| < 1. ACF decays geometrically; PACF cuts after lag 1."
        )
    with st.expander("MA(1) model"):
        st.markdown(
            "$$y_t = \\mu + \\varepsilon_t + \\theta_1 \\varepsilon_{t-1}$$"
            "\n\nAlways stationary; invertible when |θ₁| < 1. ACF cuts after lag 1; PACF decays."
        )
    with st.expander("ARIMA(p,d,q)"):
        st.markdown(
            "$$\\phi(L)(1-L)^d y_t = c + \\theta(L)\\varepsilon_t$$"
            "\n\nwhere φ(L) and θ(L) are lag polynomials. (1−L)^d applies d-th differencing."
        )
    with st.expander("Ljung–Box statistic"):
        st.markdown(
            "$$Q = n(n+2)\\sum_{k=1}^{m}\\frac{\\hat\\rho_k^2}{n-k} \\;\\sim\\; \\chi^2_{m-p-q}$$"
            "\n\nH₀: no autocorrelation up to lag m."
        )
    with st.expander("AIC / BIC"):
        st.markdown(
            "$$\\text{AIC} = -2\\ln L + 2k, \\qquad \\text{BIC} = -2\\ln L + k\\ln n$$"
            "\n\nLower is better; BIC penalises extra parameters more heavily."
        )

    st.markdown("---")
    st.subheader("💡 Suggested classroom exercise")
    st.markdown(
        """
        1. Load the **ARMA(1,1)** synthetic series in the sidebar.
        2. In the **Identification** tab, run ADF and KPSS — decide on *d*.
        3. Read the ACF/PACF and write down your candidate (p, q).
        4. Estimate your model; compare AIC to a neighbour (e.g. p±1, q±1).
        5. Run diagnostics. Do the residuals pass the Ljung–Box test?
        6. Forecast 12 periods and describe the interval width.
        7. **Repeat with Random Walk** and observe how *d = 1* is required.
        """
    )

# ===========================================================================
# TAB 1 — IDENTIFICATION
# ===========================================================================
with tabs[1]:
    st.header("1 · Identification of the Model")

    if ser is None or len(ser) < 20:
        st.warning("⚠️ Please load a series (≥ 20 observations) from the sidebar to begin.")
        st.stop()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Observations", f"{len(ser):,}")
    col2.metric("Mean", f"{ser.mean():.3f}")
    col3.metric("Std. Dev.", f"{ser.std():.3f}")
    col4.metric("Missing", int(ser.isna().sum()))

    st.subheader("Original Series")
    st.pyplot(plot_series(ser, f"{sname} — levels"))

    st.subheader("Stationarity Tests on Levels")
    c1, c2 = st.columns(2)
    with c1:
        adf = adf_test(ser)
        st.markdown("**Augmented Dickey–Fuller**")
        st.write(
            f"- Statistic: `{adf['statistic']:.4f}`  \n"
            f"- p-value: `{adf['pvalue']:.4f}`  \n"
            f"- Lags used: `{adf['lags']}`  \n"
            f"- **H₀:** unit root  →  **{adf['conclusion']}**"
        )
        if adf["pvalue"] < 0.05:
            st.success("Reject H₀: series looks stationary.")
        else:
            st.info("Fail to reject H₀: likely non-stationary (needs differencing).")
    with c2:
        try:
            kp = kpss_test(ser)
            st.markdown("**KPSS**")
            st.write(
                f"- Statistic: `{kp['statistic']:.4f}`  \n"
                f"- p-value: `{kp['pvalue']:.4f}`  \n"
                f"- Lags used: `{kp['lags']}`  \n"
                f"- **H₀:** trend-stationary  →  **{kp['conclusion']}**"
            )
            if kp["pvalue"] >= 0.05:
                st.success("Stationary per KPSS.")
            else:
                st.info("KPSS suggests non-stationarity.")
        except Exception as e:
            st.warning(f"KPSS could not be computed: {e}")

    st.markdown("---")
    st.subheader("Differencing")
    d_choice = st.radio(
        "Show series after differencing of order d =",
        [0, 1, 2], horizontal=True, index=1,
    )
    ser_d = ser.copy()
    if d_choice > 0:
        ser_d = ser.diff(d_choice).dropna()
    st.pyplot(plot_series(ser_d, f"Differenced series (d = {d_choice})"))

    if d_choice >= 1:
        p_val = adf_test(ser_d)["pvalue"]
        st.info(
            f"ADF p-value after d={d_choice}: **{p_val:.4f}** — "
            f"{'stationarity achieved ✔' if p_val < 0.05 else 'still non-stationary, consider larger d'}"
        )

    st.markdown("---")
    st.subheader("ACF & PACF Correlograms")
    st.caption(
        "Use these to identify candidate (p, q) orders. "
        "ACF tails off & PACF cuts off → AR; ACF cuts off & PACF tails off → MA."
    )
    nlags = st.slider("Number of lags to display", 10, 60, 30)
    nlags = min(nlags, max(1, len(ser_d) // 2 - 1))
    st.pyplot(plot_correlogram(ser_d, nlags=nlags))

    with st.expander("📖 Interpretation guide"):
        st.markdown(
            """
| Pattern | Suggests |
|---|---|
| ACF decays gradually, PACF cuts after lag *p* | **AR(p)** |
| ACF cuts after lag *q*, PACF decays | **MA(q)** |
| Both tail off | **ARMA(p,q)** |
| Slow, near-linear ACF decay | Non-stationary → difference (increase *d*) |
| Spikes at seasonal lags (12, 24…) | Seasonal model (SARIMA) |
            """
        )

# ===========================================================================
# TAB 2 — ESTIMATION
# ===========================================================================
with tabs[2]:
    st.header("2 · Estimation of ARIMA(p, d, q)")

    if ser is None or len(ser) < 20:
        st.warning("⚠️ Please load a series (≥ 20 observations) from the sidebar to begin.")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    p = c1.number_input("p (AR order)", 0, 5, 1, 1)
    d = c2.number_input("d (differencing)", 0, 2, 1, 1)
    q = c3.number_input("q (MA order)", 0, 5, 1, 1)
    trend = c4.selectbox("Trend", ["n", "c", "t", "ct"])

    fit_btn = st.button("🚀 Estimate model")
    if fit_btn or "fit_result" in st.session_state:
        if fit_btn:
            try:
                model = ARIMA(ser.dropna(), order=(p, d, q), trend=trend)
                res = model.fit()
                st.session_state.fit_result = res
                st.session_state.fit_order = (p, d, q, trend)
            except Exception as e:
                st.error(f"Estimation failed: {e}")
                st.stop()

        res = st.session_state.fit_result
        order = st.session_state.fit_order
        st.success(f"Model ARIMA{order[:3]} (trend='{order[3]}') estimated successfully.")

        st.subheader("Parameter Estimates")
        st.text(res.summary())

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("AIC", f"{res.aic:.3f}")
        m2.metric("BIC", f"{res.bic:.3f}")
        m3.metric("Log-likelihood", f"{res.llf:.3f}")
        sigma2 = res.params.get("sigma2", float("nan"))
        m4.metric("σ² (innovation var.)", f"{sigma2:.3f}")

        st.subheader("Coefficient Table")
        coef_df = pd.DataFrame({
            "coef": res.params,
            "std err": res.bse,
            "z": res.tvalues,
            "p>|z|": res.pvalues,
        })
        st.dataframe(coef_df.style.format("{:.4f}"), use_container_width=True)

        st.subheader("Fitted vs Actual")
        fig, ax = plt.subplots(figsize=(11, 3.4))
        ax.plot(ser.index, ser.values, label="Actual", color="#0079a5", lw=1.6)
        ax.plot(res.fittedvalues.index, res.fittedvalues.values,
                label="Fitted", color="#d1495b", lw=1.5, alpha=0.9)
        ax.legend(frameon=False, labelcolor="#1c3546")
        ax.set_title(f"ARIMA{order[:3]} — fitted values", fontweight="bold")
        fig_to_light(fig, [ax])
        fig.tight_layout()
        st.pyplot(fig)

# ===========================================================================
# TAB 3 — DIAGNOSTICS
# ===========================================================================
with tabs[3]:
    st.header("3 · Diagnostic Checking")

    if "fit_result" not in st.session_state:
        st.info("ℹ️ Estimate a model in the **Estimation** tab first.")
    else:
        res = st.session_state.fit_result
        resid = pd.Series(res.resid, index=ser.index).dropna()

        st.subheader("Residual Series")
        fig, ax = plt.subplots(figsize=(11, 3))
        ax.plot(resid.index, resid.values, color="#0079a5", lw=1.3)
        ax.axhline(0, color="#d1495b", linestyle="--", alpha=0.7)
        ax.set_title("Residuals", fontweight="bold")
        fig_to_light(fig, [ax])
        fig.tight_layout()
        st.pyplot(fig)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Residual ACF")
            fig, ax = plt.subplots(figsize=(6.5, 3.4))
            acf_lags = max(1, min(30, len(resid) // 2 - 1))
            plot_acf(resid, lags=acf_lags, ax=ax, color="#0079a5")
            for ln in ax.lines:
                ln.set_color("#1c3546")
            fig_to_light(fig, [ax])
            fig.tight_layout()
            st.pyplot(fig)

        with col2:
            st.subheader("Normal Q–Q Plot")
            fig, ax = plt.subplots(figsize=(6.5, 3.4))
            qqplot(resid, line="s", ax=ax, markerfacecolor="#0079a5",
                   markeredgecolor="#005f82", alpha=0.75)
            ax.set_title("Q-Q of residuals", fontweight="bold")
            fig_to_light(fig, [ax])
            fig.tight_layout()
            st.pyplot(fig)

        st.markdown("---")
        st.subheader("Ljung–Box Test for Autocorrelation")
        lags_lb = st.slider("Lags for Ljung–Box", 5, 30, 12)
        lb = acorr_ljungbox(resid, lags=[lags_lb], return_df=True)
        p_lb = float(lb["lb_pvalue"].iloc[0])
        st.dataframe(lb.style.format("{:.4f}"), use_container_width=True)
        if p_lb > 0.05:
            st.success(
                f"p = {p_lb:.4f} → fail to reject H₀ of no autocorrelation. "
                "Residuals look like white noise ✔"
            )
        else:
            st.warning(
                f"p = {p_lb:.4f} → evidence of residual autocorrelation. "
                "Consider a richer model."
            )

        st.subheader("Jarque–Bera Normality Test")
        jb_stat, jb_p = stats.jarque_bera(resid)
        c1, c2 = st.columns(2)
        c1.metric("JB statistic", f"{jb_stat:.3f}")
        c2.metric("p-value", f"{jb_p:.4f}")
        if jb_p > 0.05:
            st.success("Fail to reject normality — residuals are approximately normal ✔")
        else:
            st.warning("Reject normality — consider GARCH or robust inference.")

        st.subheader("Descriptive Statistics of Residuals")
        st.dataframe(
            resid.describe().to_frame().T.style.format("{:.4f}"),
            use_container_width=True,
        )

# ===========================================================================
# TAB 4 — FORECASTING
# ===========================================================================
with tabs[4]:
    st.header("4 · Forecasting")

    if "fit_result" not in st.session_state:
        st.info("ℹ️ Estimate a model in the **Estimation** tab first.")
    else:
        res = st.session_state.fit_result
        horizon = st.slider("Forecast horizon (steps)", 4, 60, 12)

        fc = res.get_forecast(steps=horizon)
        mean_fc = fc.predicted_mean
        ci = fc.conf_int(alpha=0.05)

        st.subheader(f"Point & Interval Forecast (next {horizon} periods)")
        forecast_table = pd.DataFrame({
            "Forecast": mean_fc,
            "Lower 95%": ci.iloc[:, 0],
            "Upper 95%": ci.iloc[:, 1],
        })
        st.dataframe(forecast_table.style.format("{:.3f}"), use_container_width=True)

        fig, ax = plt.subplots(figsize=(11, 4.2))
        hist = ser.dropna().iloc[-min(len(ser), 100):]
        ax.plot(hist.index, hist.values, label="History",
                color="#0079a5", lw=1.7)
        ax.plot(mean_fc.index, mean_fc.values, label="Forecast",
                color="#d1495b", lw=2.1)
        ax.fill_between(mean_fc.index, ci.iloc[:, 0], ci.iloc[:, 1],
                        color="#d1495b", alpha=0.18, label="95% PI")
        ax.set_title("Forecast with 95% prediction interval", fontweight="bold")
        ax.legend(frameon=False, labelcolor="#1c3546")
        fig_to_light(fig, [ax])
        fig.tight_layout()
        st.pyplot(fig)

        csv = forecast_table.to_csv().encode("utf-8")
        st.download_button(
            "⬇️ Download forecast CSV",
            data=csv,
            file_name="arima_forecast.csv",
            mime="text/csv",
        )

        with st.expander("📘 Notes on forecast intervals"):
            st.markdown(
                """
- Prediction intervals **widen** with the horizon — uncertainty compounds.
- For an ARIMA with unit root (*d ≥ 1*), the point forecast converges
  to a linear trend; intervals fan out indefinitely.
- Always pair any point forecast with the interval — a forecast without
  uncertainty is a half-truth in applied economics.
                """
            )

# ---------------------------------------------------------------------------
# FOOTER
# ---------------------------------------------------------------------------
st.markdown(
    "<div class='footer'>ARIMA Modeling Studio · built with Streamlit & "
    "statsmodels · for teaching econometrics</div>",
    unsafe_allow_html=True,
)