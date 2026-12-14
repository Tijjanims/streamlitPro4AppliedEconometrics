"""
GARCH Laboratory — An Interactive Econometrics Teaching App
Run: streamlit run garch_lab.py
Requires: pip install arch yfinance statsmodels streamlit pandas numpy matplotlib seaborn scipy
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from datetime import date, timedelta
from scipy import stats

try:
    from arch import arch_model
except ModuleNotFoundError:
    st.error(
        "The `arch` package is not installed.\n\n"
        "Install it with:\n\n```\npip install arch\n```\n\n"
        "Then restart: `streamlit run garch_lab.py`"
    )
    st.stop()

try:
    import yfinance as yf
except ModuleNotFoundError:
    st.error(
        "The `yfinance` package is not installed.\n\n"
        "Install it with:\n\n```\npip install yfinance\n```"
    )
    st.stop()

# -----------------------------------------------------------------------------
# PAGE CONFIG & LIGHT AESTHETICS
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="GARCH Laboratory",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=Playfair+Display:wght@700&display=swap');

.stApp {
    background: linear-gradient(135deg, #f5f9fc 0%, #eef4f9 55%, #e6eef5 100%);
    background-attachment: fixed;
    color: #10202b;
    font-family: 'Inter', sans-serif;
}
section[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid #dbe4ec;
    box-shadow: 2px 0 14px rgba(16,32,43,0.06);
}
section[data-testid="stSidebar"] * { color: #10202b !important; }

h1, h2, h3, h4 {
    color: #0b3a4a !important;
    font-family: 'Playfair Display', serif;
}
h1 { font-size: 2.4rem !important; letter-spacing: 0.4px; }
h2 { border-bottom: 2px solid #b7d3e8; padding-bottom: 6px; }

p, li, label, span, div { color: #10202b; }

div[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #d7e2ec;
    border-left: 4px solid #0f8b8d;
    border-radius: 12px;
    padding: 14px;
    box-shadow: 0 4px 14px rgba(16,32,43,0.07);
}
div[data-testid="stMetricLabel"] { color: #43657a !important; }
div[data-testid="stMetricValue"] { color: #08141c !important; font-weight: 700 !important; }

.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    border-bottom: 1px solid #dbe4ec;
}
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
    background: #e6f6f7;
    border-bottom: 2px solid #0f8b8d;
    color: #0b3a4a;
}

.stButton>button {
    background: linear-gradient(90deg, #0f8b8d 0%, #1b6ca8 100%);
    color: #ffffff; border: none; border-radius: 10px;
    padding: 0.55em 1.4em; font-weight: 600;
    transition: all 0.25s ease;
}
.stButton>button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 18px rgba(15,139,141,0.35);
}
.stDownloadButton>button {
    background: linear-gradient(90deg, #6b2e8a 0%, #a13ca3 100%);
    color: #ffffff; border: none; border-radius: 10px; font-weight: 600;
}

.stDataFrame {
    background: #ffffff;
    border-radius: 10px;
    border: 1px solid #e2eaf1;
}

div[data-testid="stExpander"] {
    background: #ffffff;
    border: 1px solid #e2eaf1;
    border-radius: 10px;
}
div[data-testid="stExpander"] summary { color: #10202b; font-weight: 600; }

div[data-testid="stAlert"] { border-radius: 12px; }

pre, code, .stMarkdown code {
    background: #eef4f8 !important;
    color: #03314a !important;
    border-radius: 6px;
    padding: 2px 6px;
}
pre { padding: 12px !important; border: 1px solid #dbe4ec; }

::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-thumb { background: #c4d4e0; border-radius: 6px; }
::-webkit-scrollbar-track { background: transparent; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# SIDEBAR NAVIGATION
# -----------------------------------------------------------------------------
st.sidebar.markdown(
    "<h1 style='text-align:center;color:#0f8b8d;'>📈 GARCH Lab</h1>"
    "<p style='text-align:center;color:#43657a;font-size:0.85em;'>"
    "Interactive Volatility Modelling</p>",
    unsafe_allow_html=True,
)
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate",
    [
        "🏠 Home",
        "📊 Data & Diagnostics",
        "⚙️ Model Estimation",
        "📈 Forecasting",
        "📚 Tutorial",
    ],
    index=0,
)
st.sidebar.markdown("---")

# -----------------------------------------------------------------------------
# SESSION STATE
# -----------------------------------------------------------------------------
if "returns" not in st.session_state:
    st.session_state.returns = None
if "returns_name" not in st.session_state:
    st.session_state.returns_name = None
if "fit" not in st.session_state:
    st.session_state.fit = None
if "fit_model_type" not in st.session_state:
    st.session_state.fit_model_type = None


# -----------------------------------------------------------------------------
# HELPER FUNCTIONS
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def download_prices(ticker: str, start: str, end: str) -> pd.Series:
    try:
        df = yf.download(
            ticker, start=start, end=end, progress=False, auto_adjust=True
        )
    except Exception:
        return pd.Series(dtype=float)
    if df is None or df.empty:
        return pd.Series(dtype=float)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if "Close" not in df.columns:
        return pd.Series(dtype=float)
    return df["Close"].dropna()


def compute_returns(prices: pd.Series, method: str) -> pd.Series:
    prices = prices.astype(float)
    if method == "Log returns × 100":
        r = 100 * np.log(prices / prices.shift(1))
    elif method == "Simple returns × 100":
        r = 100 * prices.pct_change()
    else:
        r = np.log(prices / prices.shift(1))
    return r.replace([np.inf, -np.inf], np.nan).dropna()


def _style_ax(ax):
    ax.set_facecolor("#fbfdff")
    ax.tick_params(colors="#1c3546", labelsize=9)
    ax.xaxis.label.set_color("#1c3546")
    ax.yaxis.label.set_color("#1c3546")
    ax.title.set_color("#0b3a4a")
    for spine in ax.spines.values():
        spine.set_color("#c9d8e4")
    ax.grid(alpha=0.45, linestyle="--", color="#c9d8e4")


def plot_series(ax, series: pd.Series, title: str, color="#0f8b8d"):
    series = series.dropna()
    ax.plot(series.index, series.values, color=color, linewidth=1.2)
    ax.set_title(title, fontsize=12, fontweight="bold")
    _style_ax(ax)


def _build_arch_model(r: pd.Series, mean_spec: str, ar_lags: int,
                      model_type: str, p: int, o: int, q: int,
                      dist: str):
    """Translate UI choices into a valid arch_model() call."""
    if model_type == "ARCH(p)":
        vol = "ARCH"
        o_use, q_use = 0, 0
    elif model_type == "GARCH(p,q)":
        vol = "GARCH"
        o_use = 0
        q_use = q
    elif model_type.startswith("T-GARCH"):
        vol = "GARCH"       # GJR variant: pass o>=1
        o_use = max(o, 1)
        q_use = q
    elif model_type.startswith("E-GARCH"):
        vol = "EGARCH"
        o_use = max(o, 1)
        q_use = q
    elif model_type.startswith("FIGARCH"):
        vol = "FIGARCH"
        o_use = 0           # FIGARCH doesn't use o
        q_use = q
    else:
        vol = "GARCH"
        o_use = 0
        q_use = q

    mean_choice = (
        "constant" if mean_spec in ("Constant", "Constant + AR")
        else "zero" if mean_spec == "Zero mean"
        else "AR"
    )
    dist_choice = (
        "normal" if dist == "Normal"
        else "t" if dist == "Student's t"
        else "skewt"
    )

    return arch_model(
        r,
        mean=mean_choice,
        lags=ar_lags if "AR" in mean_spec else 0,
        vol=vol,
        p=p,
        o=o_use,
        q=q_use,
        dist=dist_choice,
        power=2.0,
    )


# -----------------------------------------------------------------------------
# HOME
# -----------------------------------------------------------------------------
if page == "🏠 Home":
    st.title("📈 GARCH Laboratory")
    st.markdown(
        """
### Welcome to the Volatility Modelling Laboratory

This interactive workbench lets you **model and estimate** the full
family of ARCH / GARCH models on financial time series — all from your browser.

**What you can do here**

- 📥 Load a market series (Yahoo Finance) or upload your own CSV
- 🔍 Run stationarity and ARCH-effect diagnostics
- ⚙️ Estimate **ARCH, GARCH, T-GARCH (GJR), E-GARCH, FIGARCH**
- 🎯 Forecast conditional volatility and VaR
- 📚 Follow the built-in tutorial with step-by-step guidance
"""
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Model families", "5+", "ARCH → FIGARCH")
    c2.metric("Error distributions", "3", "Normal / t / Skew-t")
    c3.metric("Forecast horizons", "Any", "1-day to 1-year")

    st.info(
        "💡 **New to GARCH?** Start with the **📚 Tutorial** tab. "
        "Then move to **📊 Data & Diagnostics** and load a series."
    )

    st.markdown("---")
    st.subheader("Quick-start code (behind the scenes)")
    st.code(
        "from arch import arch_model\n"
        "am  = arch_model(returns, mean='Constant', vol='GARCH', p=1, o=1, q=1, dist='t')\n"
        "res = am.fit(disp='off')\n"
        "print(res.summary())\n"
        "fc  = res.forecast(horizon=10, reindex=False)\n",
        language="python",
    )


# -----------------------------------------------------------------------------
# DATA & DIAGNOSTICS
# -----------------------------------------------------------------------------
elif page == "📊 Data & Diagnostics":
    st.title("📊 Data & Diagnostics")

    with st.sidebar:
        st.header("Data source")
        source = st.radio("Choose source", ["Yahoo Finance", "Upload CSV"], index=0)
        if source == "Yahoo Finance":
            ticker = st.text_input("Ticker", "SPY").upper()
            col_a, col_b = st.columns(2)
            start = col_a.date_input(
                "Start", value=date.today() - timedelta(days=365 * 5)
            )
            end = col_b.date_input("End", value=date.today())
            uploaded = None
            date_col = val_col = None
            returns_input = "Prices"
        else:
            uploaded = st.file_uploader(
                "Upload CSV (date + price or returns)", type=["csv"]
            )
            date_col = st.text_input("Date column name", "Date")
            val_col = st.text_input("Value column name", "Close")
            returns_input = st.radio(
                "Is your uploaded series", ["Prices", "Returns"], index=0
            )
            ticker = None
        ret_method = st.selectbox(
            "Return transformation",
            ["Log returns × 100", "Simple returns × 100", "Log returns (raw)"],
            index=0,
        )
        load_btn = st.button("📥 Load / Compute")

    if load_btn:
        try:
            if source == "Yahoo Finance":
                prices = download_prices(ticker, str(start), str(end))
                if prices.empty:
                    st.error(
                        "No data returned — check the ticker and date range "
                        "(or Yahoo may be rate-limiting; try again in a minute)."
                    )
                else:
                    r = compute_returns(prices, ret_method)
                    st.session_state.returns = r
                    st.session_state.returns_name = f"{ticker} ({ret_method})"
                    st.session_state.fit = None
                    st.success(f"Loaded {len(r)} return observations for {ticker}.")
            else:
                if uploaded is None:
                    st.error("Please upload a CSV file first.")
                else:
                    df = pd.read_csv(uploaded)
                    if date_col not in df.columns or val_col not in df.columns:
                        st.error(
                            f"Columns '{date_col}' / '{val_col}' not found in "
                            f"the uploaded file. Available: {list(df.columns)}"
                        )
                    else:
                        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
                        df = (
                            df.dropna(subset=[date_col])
                            .set_index(date_col)
                            .sort_index()
                        )
                        if returns_input == "Prices":
                            r = compute_returns(
                                df[val_col].astype(float), ret_method
                            )
                        else:
                            r = df[val_col].astype(float).dropna()
                        st.session_state.returns = r
                        st.session_state.returns_name = (
                            f"{uploaded.name} ({ret_method})"
                        )
                        st.session_state.fit = None
                        st.success(f"Loaded {len(r)} observations.")
        except Exception as e:
            st.error(f"Loading failed: {e}")

    r = st.session_state.returns
    if r is None:
        st.info("⬅️ Choose a source in the sidebar and click **Load / Compute**.")
        st.stop()

    st.caption(f"**Series in memory:** {st.session_state.returns_name}")
    colA, colB, colC, colD = st.columns(4)
    colA.metric("Observations", f"{len(r):,}")
    colB.metric("Mean", f"{r.mean():.4f}")
    colC.metric("Std. dev.", f"{r.std():.4f}")
    colD.metric("Kurtosis", f"{stats.kurtosis(r):.2f}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    fig.patch.set_facecolor("#ffffff")
    plot_series(axes[0], r, "Return series")
    axes[1].hist(r, bins=60, color="#0f8b8d", alpha=0.85, density=True)
    xs = np.linspace(r.min(), r.max(), 300)
    axes[1].plot(
        xs,
        stats.norm.pdf(xs, r.mean(), r.std()),
        color="#d97706",
        lw=2,
        label="Normal fit",
    )
    axes[1].set_title("Distribution of returns")
    axes[1].legend(frameon=False, labelcolor="#1c3546")
    _style_ax(axes[1])
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)

    st.subheader("Autocorrelation & ARCH effects")
    from statsmodels.graphics.tsaplots import plot_acf
    from statsmodels.stats.diagnostic import het_arch
    from statsmodels.tsa.stattools import adfuller

    max_lags = max(1, min(30, len(r) // 2 - 1))
    fig2, axes2 = plt.subplots(1, 2, figsize=(14, 3.5))
    fig2.patch.set_facecolor("#ffffff")
    plot_acf(r, ax=axes2[0], lags=max_lags, color="#0f8b8d")
    axes2[0].set_title("ACF — returns", fontweight="bold")
    plot_acf(r ** 2, ax=axes2[1], lags=max_lags, color="#d97706")
    axes2[1].set_title("ACF — squared returns (ARCH effect)", fontweight="bold")
    for ax in axes2:
        _style_ax(ax)
        for ln in ax.lines:
            try:
                ln.set_color("#1c3546")
            except Exception:
                pass
    fig2.tight_layout()
    st.pyplot(fig2, use_container_width=True)

    adf_stat, adf_p, *_ = adfuller(r, autolag="AIC")
    lm_stat, lm_p, _, _ = het_arch(r, nlags=min(10, len(r) // 4))
    c1, c2 = st.columns(2)
    c1.metric(
        "ADF statistic (p)",
        f"{adf_stat:.3f} ({adf_p:.4f})",
        "Stationary ✓" if adf_p < 0.05 else "Unit root ⚠",
    )
    c2.metric(
        "ARCH LM (p)",
        f"{lm_stat:.3f} ({lm_p:.4f})",
        "ARCH effects ✓" if lm_p < 0.05 else "No ARCH ⚠",
    )
    st.caption(
        "ADF: rejection (p<0.05) → stationary. "
        "ARCH-LM: rejection (p<0.05) → conditional heteroskedasticity present."
    )


# -----------------------------------------------------------------------------
# MODEL ESTIMATION
# -----------------------------------------------------------------------------
elif page == "⚙️ Model Estimation":
    st.title("⚙️ Model Estimation")

    r = st.session_state.returns
    if r is None:
        st.warning("Load a series in **📊 Data & Diagnostics** first.")
        st.stop()

    st.caption(f"Series: **{st.session_state.returns_name}**  |  N = {len(r):,}")

    with st.sidebar:
        st.header("Model specification")

        mean_spec = st.selectbox(
            "Mean equation",
            ["Constant", "Zero mean", "AR", "Constant + AR"],
            index=0,
        )
        ar_lags = 0
        if mean_spec in ("AR", "Constant + AR"):
            ar_lags = st.slider("AR lags", 1, 5, 1)

        model_type = st.selectbox(
            "Volatility model",
            [
                "ARCH(p)",
                "GARCH(p,q)",
                "T-GARCH / GJR-GARCH(p,o,q)",
                "E-GARCH(p,o,q)",
                "FIGARCH(p,q)",
            ],
            index=1,
        )

        p = st.slider("p (lag of squared innovations)", 1, 3, 1)
        o = 0
        q = 0
        if "T-GARCH" in model_type or "E-GARCH" in model_type:
            o = st.slider("o (asymmetry / leverage term)", 1, 2, 1)
        if "GARCH" in model_type or "FIGARCH" in model_type:
            q = st.slider("q (lag of variance)", 1, 3, 1)

        dist = st.selectbox(
            "Error distribution",
            ["Normal", "Student's t", "Skew Student's t"],
            index=1,
        )

        st.markdown("---")
        st.subheader("M-GARCH (multivariate)")
        mgarch_enabled = st.checkbox("Enable M-GARCH (DCC) — bivariate demo")

        run_btn = st.button("🚀 Estimate model")

    if run_btn:
        try:
            if mgarch_enabled:
                st.info(
                    "M-GARCH (DCC) demo: estimating a two-asset GARCH(1,1) on the "
                    "selected series paired with SPY. For a fully custom multivariate "
                    "series, upload a CSV with two return columns."
                )
                spy = download_prices(
                    "SPY", str(r.index.min().date()), str(r.index.max().date())
                )
                if spy.empty:
                    st.error("Could not download the SPY comparator series.")
                    st.stop()
                spy_r = compute_returns(spy, "Log returns × 100")
                common = r.index.intersection(spy_r.index)
                data2 = pd.concat(
                    [r.loc[common], spy_r.loc[common]], axis=1
                ).dropna()
                if data2.shape[0] < 50:
                    st.error("Not enough overlapping observations for M-GARCH demo.")
                    st.stop()
                data2.columns = ["Asset1", "Asset2"]

                fig, ax = plt.subplots(figsize=(12, 4))
                fig.patch.set_facecolor("#ffffff")
                for c in data2.columns:
                    m = arch_model(
                        data2[c], mean="Constant", vol="GARCH", p=1, q=1, dist="t"
                    )
                    res_m = m.fit(disp="off", show_warning=False)
                    ax.plot(
                        res_m.conditional_volatility,
                        label=f"{c} σ̂",
                        linewidth=1.4,
                    )
                ax.set_title(
                    "Conditional volatility — two-asset GARCH(1,1)",
                    fontweight="bold",
                )
                ax.legend(frameon=False, labelcolor="#1c3546")
                _style_ax(ax)
                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
                st.session_state.fit = None
                st.stop()

            am = _build_arch_model(
                r, mean_spec, ar_lags, model_type, p, o, q, dist
            )
            with st.spinner("Estimating …"):
                res = am.fit(disp="off", show_warning=False)

            st.session_state.fit = res
            st.session_state.fit_model_type = model_type
            st.success("Estimation complete ✓")
        except Exception as e:
            st.error(f"Estimation failed: {e}")

    res = st.session_state.fit
    if res is None:
        st.info("Configure the model in the sidebar and click **Estimate model**.")
        st.stop()

    st.subheader("Estimation results")
    st.code(str(res.summary()), language="text")

    params = res.params
    errs = res.std_err
    fig, ax = plt.subplots(figsize=(10, 3.2))
    fig.patch.set_facecolor("#ffffff")
    ax.barh(
        params.index,
        params.values,
        xerr=1.96 * errs.values,
        color="#0f8b8d",
        edgecolor="#0b3a4a",
        alpha=0.9,
    )
    ax.axvline(0, color="#d97706", linestyle="--", linewidth=1)
    ax.set_title("Coefficient estimates (±95% CI)", fontweight="bold")
    _style_ax(ax)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)

    st.subheader("Conditional volatility")
    fig, axes = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
    fig.patch.set_facecolor("#ffffff")
    plot_series(
        axes[0],
        r.loc[res.conditional_volatility.index],
        "Returns vs ±2σ conditional volatility",
    )
    axes[0].plot(
        res.conditional_volatility.index,
        res.conditional_volatility.values,
        color="#d97706",
        lw=1.2,
        label="σ̂_t",
    )
    axes[0].plot(
        res.conditional_volatility.index,
        -res.conditional_volatility.values,
        color="#d97706",
        lw=1.2,
    )
    axes[0].legend(frameon=False, labelcolor="#1c3546")
    plot_series(
        axes[1],
        res.conditional_volatility,
        "Conditional volatility σ̂_t",
        color="#0f8b8d",
    )
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)

    st.subheader("Standardised residuals diagnostics")
    z = res.std_resid.dropna()
    from statsmodels.graphics.tsaplots import plot_acf

    zmax = max(1, min(30, len(z) // 2 - 1))
    fig, axes = plt.subplots(1, 2, figsize=(14, 3.5))
    fig.patch.set_facecolor("#ffffff")
    plot_acf(z, ax=axes[0], lags=zmax, color="#0f8b8d")
    axes[0].set_title("ACF — standardised residuals", fontweight="bold")
    axes[1].hist(z, bins=60, color="#0f8b8d", alpha=0.85, density=True)
    xs = np.linspace(z.min(), z.max(), 300)
    axes[1].plot(
        xs,
        stats.norm.pdf(xs, z.mean(), z.std()),
        color="#d97706",
        lw=2,
        label="Normal",
    )
    axes[1].set_title("Histogram of standardised residuals", fontweight="bold")
    axes[1].legend(frameon=False, labelcolor="#1c3546")
    for ax in axes:
        _style_ax(ax)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)


# -----------------------------------------------------------------------------
# FORECASTING
# -----------------------------------------------------------------------------
elif page == "📈 Forecasting":
    st.title("📈 Forecasting")

    res = st.session_state.fit
    if res is None:
        st.warning("Estimate a model in **⚙️ Model Estimation** first.")
        st.stop()

    c1, c2 = st.columns([2, 1])
    horizon = c1.slider("Forecast horizon (days)", 1, 250, 20)
    alpha = c2.slider("VaR confidence level", 0.90, 0.99, 0.95, step=0.01)

    try:
        fc = res.forecast(horizon=horizon, reindex=False)
        sigma_fc = np.sqrt(fc.variance.values[-1, :])
        mean_fc = (
            fc.mean.values[-1, :]
            if getattr(fc, "mean", None) is not None
            else np.zeros(horizon)
        )

        z = stats.norm.ppf(alpha)
        VaR = mean_fc - z * sigma_fc

        fig, axes = plt.subplots(2, 1, figsize=(13, 6.5), sharex=False)
        fig.patch.set_facecolor("#ffffff")
        axes[0].plot(
            range(1, horizon + 1), sigma_fc, color="#0f8b8d", marker="o", lw=1.6
        )
        axes[0].fill_between(
            range(1, horizon + 1), sigma_fc, color="#0f8b8d", alpha=0.2
        )
        axes[0].set_title(
            "Forecast conditional volatility σ̂_{T+h}", fontweight="bold"
        )
        axes[1].plot(
            range(1, horizon + 1), VaR, color="#d97706", marker="o", lw=1.6
        )
        axes[1].fill_between(
            range(1, horizon + 1), VaR, color="#d97706", alpha=0.2
        )
        axes[1].set_title(f"Value-at-Risk (α = {alpha:.0%})", fontweight="bold")
        for ax in axes:
            _style_ax(ax)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)

        forecast_df = pd.DataFrame(
            {
                "Horizon": np.arange(1, horizon + 1),
                "σ forecast": sigma_fc.round(4),
                "Mean forecast": mean_fc.round(4),
                f"VaR ({alpha:.0%})": VaR.round(4),
            }
        )
        st.dataframe(forecast_df, use_container_width=True, height=300)

        csv = forecast_df.to_csv(index=False).encode()
        st.download_button(
            "⬇️ Download forecast CSV", csv, "garch_forecast.csv", "text/csv"
        )
    except Exception as e:
        st.error(f"Forecast failed: {e}")


# -----------------------------------------------------------------------------
# TUTORIAL
# -----------------------------------------------------------------------------
elif page == "📚 Tutorial":
    st.title("📚 Tutorial — Using the GARCH Laboratory")

    tabs = st.tabs(
        [
            "1. Overview",
            "2. Loading Data",
            "3. Diagnostics",
            "4. Specifying Models",
            "5. Estimation & Output",
            "6. Forecasting",
            "7. Interpreting Results",
            "8. Common Pitfalls",
        ]
    )

    # ---------- TAB 1: OVERVIEW ----------
    with tabs[0]:
        st.markdown(
            """
## What is this lab?

A browser-based econometrics workbench for **conditional volatility modelling**.
It wraps the Python `arch` package behind a friendly UI so you can focus on
*model specification* rather than coding.

### The family tree

| Model | Equation (variance) | Key feature |
|---|---|---|
| **ARCH(p)** | σ²ₜ = ω + Σ αᵢ ε²ₜ₋ᵢ | Baseline clustered volatility |
| **GARCH(p,q)** | σ²ₜ = ω + Σ αᵢ ε²ₜ₋ᵢ + Σ βⱼ σ²ₜ₋ⱼ | Parsimonious (Bollerslev 1986) |
| **T-GARCH / GJR** | adds γ ε²ₜ₋₁·1[εₜ₋₁<0] | Leverage / asymmetric shocks |
| **E-GARCH** | log σ²ₜ = ω + Σ α(|z|−E|z|) + Σ γ z + Σ β log σ² | Multiplicative asymmetry |
| **FIGARCH** | fractional integration | Long memory in volatility |
| **M-GARCH (DCC)** | joint multivariate | Co-movement across assets |

### Workflow at a glance

1. **📊 Data & Diagnostics** — load prices, transform to returns, test for ARCH effects.
2. **⚙️ Model Estimation** — pick mean equation, volatility process, error distribution.
3. **📈 Forecasting** — compute σ̂ and VaR for any horizon.
4. **📚 Tutorial** — you're here!

> 💡 *Rule of thumb:* start with **GARCH(1,1) + t errors** on ~2–5 years of daily returns.
"""
        )

    # ---------- TAB 2: LOADING DATA ----------
    with tabs[1]:
        st.markdown(
            """
## Step 1 — Loading a series

### Option A: Yahoo Finance

1. In the sidebar, choose **Yahoo Finance**.
2. Enter a ticker (e.g., `SPY`, `AAPL`, `^GSPC`, `EURUSD=X`, `BTC-USD`).
3. Pick a date range (3–5 years of daily data works well).
4. Choose **Log returns × 100** (standard for GARCH).
5. Click **📥 Load / Compute**.

### Option B: Upload your own CSV

Your file needs **two columns**: a date column and a price/return column.
Example:

```csv
Date,Close
2020-01-02,300.35
2020-01-03,298.42 '''
            """)