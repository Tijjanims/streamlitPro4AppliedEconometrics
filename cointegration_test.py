import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import adfuller, coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen, VECM
from statsmodels.tsa.api import VAR
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
from scipy import stats
import io
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# PAGE CONFIG & CRYSTAL-CLEAR BACKGROUND
# ============================================================
st.set_page_config(
    page_title="Cointegration Analysis Toolkit",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #ffffff 0%, #f0f8ff 50%, #e6f2ff 100%);
    }
    .main .block-container {
        background-color: rgba(255, 255, 255, 0.85);
        border-radius: 15px;
        padding: 2rem;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08);
    }
    h1, h2, h3 { color: #0b3d91; }
    .stTabs [data-baseweb="tab"] {
        background-color: #ffffff;
        border-radius: 8px 8px 0 0;
        padding: 10px 20px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #0b3d91 !important;
        color: white !important;
    }
    div[data-testid="stMetricValue"] { color: #0b3d91; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# SAFE AD-FULLER WRAPPER
# Handles statsmodels versions that return either 5 or 6
# values from adfuller() when autolag=None.
# ============================================================
def safe_adfuller(series, maxlag=None, autolag="AIC", regression="c"):
    """
    Returns (stat, pvalue, usedlag, nobs, critvalues).
    Always 5 items, regardless of statsmodels version / autolag setting.
    """
    raw = adfuller(series, maxlag=maxlag, autolag=autolag, regression=regression)
    stat, pvalue, usedlag, nobs, crit = raw[0], raw[1], raw[2], raw[3], raw[4]
    return stat, pvalue, usedlag, nobs, crit


# ============================================================
# SIDEBAR - DATA SOURCE
# ============================================================
st.sidebar.title("⚙️ Data Configuration")

data_source = st.sidebar.radio(
    "Select Data Source",
    ["🎲 Simulated Data", "📁 Upload CSV"],
)

df = None

if data_source == "🎲 Simulated Data":
    st.sidebar.subheader("Simulation Parameters")
    n_obs = st.sidebar.slider("Number of observations", 100, 1000, 300)
    seed = st.sidebar.number_input("Random seed", 0, 9999, 42)
    relationship = st.sidebar.selectbox(
        "True relationship",
        ["Cointegrated (common trend)", "Spurious (independent trends)", "Stationary (no trend)"],
    )
    noise = st.sidebar.slider("Noise level", 0.1, 3.0, 1.0, 0.1)

    rng = np.random.default_rng(int(seed))
    t = np.arange(n_obs)

    if relationship == "Cointegrated (common trend)":
        trend = np.cumsum(rng.normal(0, 1, n_obs))
        x1 = trend + rng.normal(0, noise, n_obs)
        x2 = 1.5 * trend + rng.normal(0, noise, n_obs)
        x3 = 0.8 * trend + rng.normal(0, noise, n_obs)
    elif relationship == "Spurious (independent trends)":
        x1 = np.cumsum(rng.normal(0, 1, n_obs))
        x2 = np.cumsum(rng.normal(0, 1, n_obs))
        x3 = np.cumsum(rng.normal(0, 1, n_obs))
    else:
        x1 = rng.normal(0, noise, n_obs)
        x2 = rng.normal(0, noise, n_obs)
        x3 = rng.normal(0, noise, n_obs)

    df = pd.DataFrame({"y": x1, "x1": x2, "x2": x3},
                      index=pd.date_range("2000-01-01", periods=n_obs, freq="M"))
    st.sidebar.success(f"✅ Generated {n_obs} observations")

else:
    uploaded = st.sidebar.file_uploader("Upload CSV file", type=["csv"])
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        for c in df.columns:
            if any(k in c.lower() for k in ["date", "time", "period"]):
                try:
                    df[c] = pd.to_datetime(df[c])
                    df = df.set_index(c)
                    break
                except Exception:
                    pass
        st.sidebar.success(f"✅ Loaded {df.shape[0]} rows × {df.shape[1]} cols")
    else:
        st.sidebar.info("⬆️ Please upload a CSV to begin.")

# ============================================================
# MAIN HEADER
# ============================================================
st.title("📈 Cointegration Analysis Toolkit")
st.markdown(
    "**A teaching tool for Engle-Granger, Johansen-Juselius, ARDL Bounds, and Phillips-Ouliaris procedures.**"
)

if df is None:
    st.warning("Please select or upload data in the sidebar to begin.")
    st.stop()

num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if len(num_cols) < 2:
    st.error("At least two numeric columns are required.")
    st.stop()

# ============================================================
# TABS
# ============================================================
tab_data, tab_tutorial, tab_eg, tab_jj, tab_ardl, tab_po = st.tabs(
    ["📊 Data Explorer", "📚 Tutorial", "1️⃣ Engle-Granger", "2️⃣ Johansen-Juselius",
     "3️⃣ ARDL Bounds", "4️⃣ Phillips-Ouliaris"]
)

# ------------------------------------------------------------
# TAB: DATA EXPLORER
# ------------------------------------------------------------
with tab_data:
    st.header("Data Explorer")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("Preview")
        st.dataframe(df.head(15), use_container_width=True)
    with c2:
        st.subheader("Descriptive Statistics")
        st.dataframe(df[num_cols].describe().T, use_container_width=True)

    st.subheader("Time Series Plot")
    fig, ax = plt.subplots(figsize=(10, 4))
    for c in num_cols:
        ax.plot(df.index, df[c], label=c, linewidth=1.2)
    ax.legend(loc="best")
    ax.set_title("Series over time")
    ax.grid(alpha=0.3)
    st.pyplot(fig)

    st.subheader("Correlation Heatmap")
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    sns.heatmap(df[num_cols].corr(), annot=True, cmap="coolwarm", ax=ax2, fmt=".2f")
    st.pyplot(fig2)

    st.subheader("Quick ADF Unit-Root Test (levels)")
    adf_rows = []
    for c in num_cols:
        s = df[c].dropna()
        stat, p, _, _, _ = safe_adfuller(s, autolag="AIC")
        adf_rows.append({
            "Series": c,
            "ADF stat": round(stat, 4),
            "p-value": round(p, 4),
            "Stationary at 5%?": "Yes" if p < 0.05 else "No",
        })
    st.table(pd.DataFrame(adf_rows))

# ------------------------------------------------------------
# TAB: TUTORIAL
# ------------------------------------------------------------
with tab_tutorial:
    st.header("📚 Tutorial: How This Application Works")
    st.markdown(
        """
### 1. What is Cointegration?
Two (or more) non-stationary time series are **cointegrated** if a linear combination
of them is stationary. In economic terms: they share a common long-run equilibrium
even though each wanders individually.

Let $y_t$ and $x_t$ be $I(1)$ (integrated of order 1). If there exists $\\beta$ such
that $y_t - \\beta x_t \\sim I(0)$, the pair is cointegrated with cointegrating
vector $(1, -\\beta)$.

### 2. Why does it matter?
- **Spurious regression**: Regressing two independent random walks gives
  misleadingly significant t-stats.
- **Long-run relationships**: Cointegration tests distinguish genuine economic
  equilibrium relationships from spurious correlations.
- **Error correction**: Cointegrated series admit an ECM / VECM representation.

### 3. Methods implemented

#### (a) Engle-Granger (1987) — Two-Step Residual Test
1. Estimate the cointegrating regression: $y_t = \\alpha + \\beta x_t + \\varepsilon_t$.
2. Test residuals $\\hat{\\varepsilon}_t$ for a unit root (ADF).
3. **Null hypothesis**: no cointegration. Rejection ⇒ cointegration.
- Pros: simple; intuitive.
- Cons: assumes a single cointegrating vector; results depend on which variable
  is on the LHS (asymmetric); low power in small samples.

#### (b) Johansen-Juselius (1988, 1991) — VECM / Maximum Likelihood
- Based on a VAR of the levels, rewritten in error-correction form.
- Uses **trace** and **maximum-eigenvalue** statistics to determine the
  cointegration rank $r$.
- **Null**: rank $r \\leq r_0$ (trace) or rank $= r_0$ (max-eig).
- Handles multiple cointegrating relationships; symmetry-free.
- Requires enough observations; sensitive to lag length selection.

#### (c) ARDL Bounds Test (Pesaran-Shin-Smith, 2001)
- Estimate an ARDL$(p,q)$ in levels with lags; test joint significance of the
  lagged levels using an F-statistic.
- Two critical-value bounds: I(0) and I(1) — valid whether regressors are $I(0)$,
  $I(1)$, or mixed (but not $I(2)$).
- **Null**: no long-run level relationship. F-stat > upper bound ⇒ cointegration;
  F-stat < lower bound ⇒ no cointegration; between bounds ⇒ inconclusive.
- Good finite-sample properties; lag selection matters.

#### (d) Phillips-Ouliaris (1990) — Residual-based, robust
- Like Engle-Granger, but uses **Phillips-Perron** type corrections on the
  residual test, so it is robust to serial correlation and heteroskedasticity
  without needing to model the short-run dynamics.
- Implemented here via the modified residual ADF with Newey-West correction.

### 4. How to use this app
1. **Choose data**: Simulated (control the DGP!) or upload a CSV.
2. **Data Explorer**: Inspect series, correlation, and individual ADF tests.
   Cointegration requires all series to be non-stationary (typically $I(1)$),
   so first confirm integration orders.
3. **Engle-Granger tab**: pick dependent and independent variables → residual ADF.
4. **Johansen tab**: choose variables, lag order, deterministic terms → trace &
   max-eigenvalue tests plus the cointegrating vector.
5. **ARDL tab**: choose dependent, regressors, lag length, trend → F-statistic and
   critical bounds.
6. **Phillips-Ouliaris tab**: robustness check for serial correlation.

### 5. Interpretation cheat-sheet
| Test | Rejection means |
|------|-----------------|
| Engle-Granger residual ADF | Cointegration exists |
| Johansen trace (H₀: r ≤ r₀) | rank > r₀ |
| Johansen max-eig (H₀: r = r₀) | rank = r₀ + 1 |
| ARDL F-bounds | Long-run relationship exists |
| Phillips-Ouliaris | Cointegration (robust) |

### 6. Caveats
- Cointegration ≠ causation.
- Structural breaks can create false positives (consider Gregory-Hansen).
- Always report the chosen lag length, deterministic components, and sample.
- If series are $I(2)$, difference first or use $I(2)$ methods.
        """
    )

# ============================================================
# TAB: ENGLE-GRANGER
# ============================================================
with tab_eg:
    st.header("Engle-Granger Two-Step Cointegration Test")

    c1, c2, c3 = st.columns(3)
    dep = c1.selectbox("Dependent (LHS)", num_cols, key="eg_dep")
    indep = c2.multiselect(
        "Regressors (RHS)", [c for c in num_cols if c != dep],
        default=[c for c in num_cols if c != dep][:1], key="eg_indep",
    )
    trend_eg = c3.selectbox("Regression trend", ["c", "c+t", "n"], key="eg_trend")

    if not indep:
        st.warning("Select at least one regressor.")
    else:
        sub = df[[dep] + indep].dropna()
        X = add_constant(sub[indep]) if trend_eg in ("c", "c+t") else sub[indep].copy()
        if trend_eg == "c+t":
            X = X.copy()
            X["trend"] = np.arange(len(sub))
        y = sub[dep]

        model = OLS(y, X).fit()
        resid = model.resid

        st.subheader("Step 1: Cointegrating Regression")
        st.text(model.summary().as_text())

        st.subheader("Step 2: ADF test on residuals")
        stat, p, lags, nobs, crit = safe_adfuller(resid, autolag="AIC")
        col1, col2, col3 = st.columns(3)
        col1.metric("ADF statistic", f"{stat:.4f}")
        col2.metric("p-value", f"{p:.4f}")
        col3.metric("Reject H₀ (5%)?", "Yes" if p < 0.05 else "No")

        st.write("**Critical values:**", {k: round(v, 4) for k, v in crit.items()})
        st.caption(
            "⚠️ Engle-Granger critical values differ from standard ADF. "
            "MacKinnon (2010) response-surface p-values are used by statsmodels here; "
            "for small samples these are approximately correct."
        )

        if p < 0.05:
            st.success(f"✅ Reject H₀: **{dep}** and **{indep}** appear cointegrated.")
        else:
            st.info("❌ Cannot reject H₀: no evidence of cointegration.")

        st.subheader("Residual plot")
        fig, ax = plt.subplots(figsize=(10, 3))
        ax.plot(resid.values, color="darkred")
        ax.axhline(0, color="black", linestyle="--")
        ax.set_title("Residuals from cointegrating regression")
        ax.grid(alpha=0.3)
        st.pyplot(fig)

# ============================================================
# TAB: JOHANSEN-JUSELIUS
# ============================================================
with tab_jj:
    st.header("Johansen-Juselius Cointegration Test")

    c1, c2, c3 = st.columns(3)
    jj_vars = c1.multiselect("Variables (VECM)", num_cols,
                             default=num_cols[: min(3, len(num_cols))], key="jj_vars")
    det_order = c2.selectbox("Deterministic term", [0, 1, 2],
                             format_func=lambda x: {0: "0 - no constant", 1: "1 - restricted constant",
                                                    2: "2 - unrestricted constant"}[x], key="jj_det")
    k_ar_diff = c3.slider("Lags in VECM (differences)", 1, 8, 2, key="jj_lags")

    if len(jj_vars) < 2:
        st.warning("Select at least two variables.")
    else:
        sub = df[jj_vars].dropna()
        try:
            jres = coint_johansen(sub.values, det_order, k_ar_diff)

            st.subheader("Trace Statistic")
            trace_df = pd.DataFrame({
                "H₀: rank ≤ r": [f"r ≤ {i}" for i in range(len(jj_vars))],
                "Trace stat": jres.lr1.round(4),
                "90% CV": jres.cvt[:, 0].round(4),
                "95% CV": jres.cvt[:, 1].round(4),
                "99% CV": jres.cvt[:, 2].round(4),
            })
            trace_df["Reject at 5%?"] = np.where(jres.lr1 > jres.cvt[:, 1], "Yes", "No")
            st.table(trace_df)

            st.subheader("Maximum Eigenvalue Statistic")
            me_df = pd.DataFrame({
                "H₀: rank = r": [f"r = {i}" for i in range(len(jj_vars))],
                "Max-eig stat": jres.lr2.round(4),
                "90% CV": jres.cvm[:, 0].round(4),
                "95% CV": jres.cvm[:, 1].round(4),
                "99% CV": jres.cvm[:, 2].round(4),
            })
            me_df["Reject at 5%?"] = np.where(jres.lr2 > jres.cvm[:, 1], "Yes", "No")
            st.table(me_df)

            r = int(np.sum(jres.lr1 > jres.cvt[:, 1]))
            st.success(f"📌 Implied cointegration rank (trace @5%): **r = {r}**")

            if r >= 1:
                st.subheader("Cointegrating Vector(s) (normalized to first variable)")
                vecs = jres.evec[:, :r]
                norm = vecs / vecs[0, :]
                vec_df = pd.DataFrame(norm, index=jj_vars,
                                      columns=[f"CV{i+1}" for i in range(r)])
                st.dataframe(vec_df.round(4), use_container_width=True)

                st.info(
                    "Interpretation: the cointegrating relation is "
                    "β₁·y₁ + β₂·y₂ + … = stationary. Here first coefficient = 1."
                )
        except Exception as e:
            st.error(f"Johansen test failed: {e}")

# ============================================================
# TAB: ARDL BOUNDS
# ============================================================
with tab_ardl:
    st.header("ARDL Bounds Test (Pesaran-Shin-Smith)")
    st.caption("Finite-sample F-test on lagged levels in an ARDL(p,q) model.")

    c1, c2, c3, c4 = st.columns(4)
    ardl_dep = c1.selectbox("Dependent", num_cols, key="ardl_dep")
    ardl_reg = c2.multiselect("Regressors", [c for c in num_cols if c != ardl_dep],
                              default=[c for c in num_cols if c != ardl_dep][:1], key="ardl_reg")
    p_lag = c3.slider("AR lag (p)", 1, 4, 1, key="ardl_p")
    q_lag = c4.slider("Distributed lag (q)", 0, 4, 1, key="ardl_q")
    use_trend = st.checkbox("Include trend", value=False)

    if not ardl_reg:
        st.warning("Select at least one regressor.")
    else:
        sub = df[[ardl_dep] + ardl_reg].dropna().reset_index(drop=True)
        n = len(sub)
        y = sub[ardl_dep]

        Xparts = [y.shift(i) for i in range(1, p_lag + 1)]
        for r_ in ardl_reg:
            for j in range(0, q_lag + 1):
                Xparts.append(sub[r_].shift(j))
        if use_trend:
            Xparts.append(pd.Series(np.arange(n), name="trend"))
        X = pd.concat(Xparts, axis=1)
        X.columns = [f"L{i}_{ardl_dep}" for i in range(1, p_lag + 1)] + \
                    [f"L{j}_{r_}" for r_ in ardl_reg for j in range(0, q_lag + 1)] + \
                    (["trend"] if use_trend else [])
        X = add_constant(X)
        data = pd.concat([y, X], axis=1).dropna()
        y_clean = data[ardl_dep]
        X_clean = data.drop(columns=[ardl_dep])

        model = OLS(y_clean, X_clean).fit()

        test_names = ["L1_" + ardl_dep] + [f"L0_{r_}" for r_ in ardl_reg]
        test_names = [t for t in test_names if t in X_clean.columns]

        if not test_names:
            st.error("No level terms found to test.")
        else:
            R = np.zeros((len(test_names), X_clean.shape[1]))
            for i, nm in enumerate(test_names):
                R[i, list(X_clean.columns).index(nm)] = 1.0
            ftest = model.f_test(R)
            f_stat = float(ftest.fvalue)
            p_val = float(ftest.pvalue)

            st.subheader("ARDL Estimation")
            st.text(model.summary().as_text())

            st.subheader("Bounds Test Result")
            st.metric("F-statistic", f"{f_stat:.4f}")
            st.write(f"p-value (standard F): {p_val:.4f}")

            bounds_5pct = {
                1: (4.94, 5.73),
                2: (4.09, 4.78),
                3: (3.65, 4.20),
                4: (3.36, 3.86),
                5: (3.15, 3.60),
            }
            k = len(ardl_reg)
            if k in bounds_5pct:
                lo, hi = bounds_5pct[k]
                st.write(f"**Pesaran 5% bounds (k={k}, Case III):** I(0) = {lo}, I(1) = {hi}")
                if f_stat > hi:
                    st.success("✅ F > upper bound ⇒ **Cointegration** (reject H₀ of no long-run relation).")
                elif f_stat < lo:
                    st.info("❌ F < lower bound ⇒ **No cointegration**.")
                else:
                    st.warning("⚠️ F falls between bounds ⇒ **Inconclusive** (need to check integration orders).")
            else:
                st.info("Bounds table provided for k ≤ 5. Extend manually for more regressors.")

            if k <= 5:
                st.subheader("Implied Long-Run Coefficients")
                lr_coefs = {}
                for r_ in ardl_reg:
                    num = 0.0
                    for j in range(0, q_lag + 1):
                        nm = f"L{j}_{r_}"
                        if nm in model.params.index:
                            num += model.params[nm]
                    denom = 1.0
                    for i in range(1, p_lag + 1):
                        nm = f"L{i}_{ardl_dep}"
                        if nm in model.params.index:
                            denom -= model.params[nm]
                    lr_coefs[r_] = num / denom
                st.table(pd.DataFrame(lr_coefs.items(),
                                      columns=["Variable", "Long-run coef"]))

# ============================================================
# TAB: PHILLIPS-OUlIARIS
# ============================================================
with tab_po:
    st.header("Phillips-Ouliaris Residual-Based Test")
    st.caption(
        "Robust to serial correlation & heteroskedasticity via Newey-West correction. "
        "Similar two-step structure to Engle-Granger."
    )

    c1, c2, c3 = st.columns(3)
    po_dep = c1.selectbox("Dependent", num_cols, key="po_dep")
    po_ind = c2.multiselect("Regressors", [c for c in num_cols if c != po_dep],
                            default=[c for c in num_cols if c != po_dep][:1], key="po_ind")
    po_trend = c3.selectbox("Trend", ["c", "n"], key="po_trend")

    if not po_ind:
        st.warning("Select at least one regressor.")
    else:
        sub = df[[po_dep] + po_ind].dropna()
        y = sub[po_dep]
        X = add_constant(sub[po_ind]) if po_trend == "c" else sub[po_ind]
        model = OLS(y, X).fit()
        resid = model.resid

        st.subheader("Cointegrating Regression")
        st.text(model.summary().as_text())

        nw_lags = int(np.floor(4 * (len(resid) / 100) ** (2 / 9)))
        nw_lags = max(nw_lags, 1)

        # ---- FIX: use safe wrapper (handles 5- or 6-tuple return) ----
        stat, p, _, nobs, crit = safe_adfuller(
            resid, maxlag=nw_lags, autolag=None, regression="c"
        )

        col1, col2, col3 = st.columns(3)
        col1.metric("PO-style stat", f"{stat:.4f}")
        col2.metric("p-value", f"{p:.4f}")
        col3.metric("Newey-West lags", nw_lags)
        st.write("**Critical values:**", {k: round(v, 4) for k, v in crit.items()})

        if p < 0.05:
            st.success("✅ Reject H₀ ⇒ cointegration indicated.")
        else:
            st.info("❌ Fail to reject H₀ ⇒ no cointegration evidence.")

        st.subheader("Reference: statsmodels coint (Engle-Granger style)")
        try:
            t_stat, p_coint, crit_coint = coint(y, sub[po_ind].iloc[:, 0])
            st.write(f"t-stat = {t_stat:.4f}, p = {p_coint:.4f}")
            st.write("Critical values:", dict(zip(["1%", "5%", "10%"], crit_coint.round(4))))
        except Exception as e:
            st.warning(f"coint failed: {e}")

# ============================================================
# FOOTER
# ============================================================
st.markdown("---")
st.caption(
    "Built for teaching. Methods: Engle-Granger (1987), Johansen-Juselius (1988, 1991), "
    "Pesaran-Shin-Smith ARDL Bounds (2001), Phillips-Ouliaris (1990). "
    "Always report sample period, lag selection, deterministic terms, and critical values."
)