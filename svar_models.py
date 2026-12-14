"""
SVAR Analysis Studio (Extended + Fixed)
========================================
Complete teaching tool for Structural VAR analysis.

Fixes applied:
  - Sign restrictions einsum subscript bug fixed (irf_u @ Q now contracts
    correctly on the shock dimension).

Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.linalg import cholesky
from statsmodels.tsa.stattools import adfuller, grangercausalitytests
from statsmodels.stats.diagnostic import acorr_ljungbox
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# PAGE + STYLES
# ============================================================
st.set_page_config(
    page_title="SVAR Analysis Studio",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #e8eef5 50%, #f0f4f8 100%);
    }
    .main .block-container {
        background: rgba(255, 255, 255, 0.92);
        backdrop-filter: blur(10px);
        border-radius: 16px;
        padding: 2rem;
        box-shadow: 0 8px 32px rgba(0,0,0,0.08);
        border: 1px solid rgba(255,255,255,0.8);
    }
    h1, h2, h3 { color: #1a365d !important; font-weight: 700 !important; }
    h1 {
        background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    [data-testid="stSidebar"] {
        background: rgba(255,255,255,0.95);
        backdrop-filter: blur(10px);
        border-right: 1px solid rgba(59,130,246,0.15);
    }
    [data-testid="stSidebar"] * { color: #1e3a8a !important; }
    .stButton > button {
        background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%);
        color: white !important; border-radius: 10px; border: none;
        padding: 0.6rem 1.5rem; font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 12px rgba(59,130,246,0.3);
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(59,130,246,0.45);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px; background: rgba(241,245,249,0.7);
        padding: 8px; border-radius: 12px;
    }
    .stTabs [data-baseweb="tab"] {
        background: white; border-radius: 8px; padding: 10px 20px;
        font-weight: 600; color: #1e3a8a;
        border: 1px solid rgba(59,130,246,0.2);
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%) !important;
        color: white !important;
    }
    .stAlert { border-radius: 12px; border-left: 4px solid #3b82f6; }
    .stDataFrame {
        border-radius: 10px; overflow: hidden;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    }
    [data-testid="stMetricValue"] { color: #1e3a8a !important; font-weight: 700; }
    .callout {
        background: linear-gradient(135deg, #eff6ff 0%, #dbeafe 100%);
        border-left: 4px solid #3b82f6;
        padding: 1rem 1.25rem; border-radius: 10px;
        margin: 1rem 0; color: #1e3a8a;
    }
    .warning-callout {
        background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%);
        border-left: 4px solid #f59e0b;
        padding: 1rem 1.25rem; border-radius: 10px;
        margin: 1rem 0; color: #78350f;
    }
    .success-callout {
        background: linear-gradient(135deg, #d1fae5 0%, #a7f3d0 100%);
        border-left: 4px solid #10b981;
        padding: 1rem 1.25rem; border-radius: 10px;
        margin: 1rem 0; color: #065f46;
    }
    .danger-callout {
        background: linear-gradient(135deg, #fee2e2 0%, #fecaca 100%);
        border-left: 4px solid #dc2626;
        padding: 1rem 1.25rem; border-radius: 10px;
        margin: 1rem 0; color: #7f1d1d;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# CORE SVAR HELPERS
# ============================================================
@st.cache_data
def generate_sample_data(n=200, seed=42):
    np.random.seed(seed)
    A0 = np.array([[1.0, 0.0, 0.0],
                   [-0.5, 1.0, 0.0],
                   [0.3, -0.4, 1.0]])
    A0inv = np.linalg.inv(A0)
    B = np.array([[0.6, 0.1, 0.0],
                  [0.2, 0.5, 0.1],
                  [0.1, 0.2, 0.7]])
    Sigma_eps = np.diag([1.0, 0.8, 0.5])
    Y = np.zeros((n, 3))
    eps = np.random.randn(n, 3) @ Sigma_eps
    for t in range(1, n):
        Y[t] = B @ Y[t-1] + A0inv @ eps[t]
    dates = pd.date_range(start='2000-01-01', periods=n, freq='QE')
    return pd.DataFrame(Y, columns=['GDP_growth', 'Inflation', 'Interest_rate'],
                        index=dates)


def prepare_data(df, lags):
    data = df.values
    T, K = data.shape
    Y = data[lags:, :]
    X = np.ones((T - lags, 1))
    for i in range(1, lags + 1):
        X = np.hstack([X, data[lags - i:T - i, :]])
    return Y, X


def estimate_var_ols(df, lags):
    Y, X = prepare_data(df, lags)
    XtX_inv = np.linalg.pinv(X.T @ X)
    B = XtX_inv @ X.T @ Y
    resid = Y - X @ B
    Sigma_u = (resid.T @ resid) / (len(Y) - X.shape[1])
    return B, resid, Sigma_u, X, Y


def companion_matrix(B, K, lags):
    A = np.zeros((K * lags, K * lags))
    A[:K, :] = B[1:, :].T
    if lags > 1:
        A[K:, :-K] = np.eye(K * (lags - 1))
    return A


def compute_irf_from_P(B, P, K, lags, horizon=20):
    """IRF given impact matrix P (K×K). irf[h, response, shock]."""
    A = companion_matrix(B, K, lags)
    irf = np.zeros((horizon, K, K))
    resp = np.zeros((K * lags, K))
    resp[:K, :] = P
    irf[0] = P
    for h in range(1, horizon):
        resp = A @ resp
        irf[h] = resp[:K, :]
    return irf


def compute_fevd(irf):
    """fevd[h, response, shock] as fractions summing to 1 across shocks."""
    H, K, _ = irf.shape
    sq = irf ** 2
    cum = np.cumsum(sq, axis=0)
    total = cum.sum(axis=2, keepdims=True)
    fevd = np.divide(cum, total, out=np.zeros_like(cum), where=total > 1e-12)
    return fevd


def identify_cholesky(Sigma_u):
    return cholesky(Sigma_u, lower=True)


def identify_longrun(B, Sigma_u, K, lags):
    """Blanchard–Quah long-run identification."""
    A_sum = B[1:, :].T
    Ai_list = [A_sum[:, i*K:(i+1)*K] for i in range(lags)]
    A_total = sum(Ai_list)
    I_minus = np.eye(K) - A_total
    try:
        C = np.linalg.inv(I_minus)
    except np.linalg.LinAlgError:
        C = np.linalg.pinv(I_minus)
    Omega = C @ Sigma_u @ C.T
    try:
        C1 = cholesky(Omega, lower=True)
    except np.linalg.LinAlgError:
        w, V = np.linalg.eigh(Omega)
        w = np.clip(w, 1e-10, None)
        C1 = V @ np.diag(np.sqrt(w)) @ V.T
    P = np.linalg.solve(C, C1)
    return P, C1


def _random_rotation(K, rng):
    """Haar-random orthogonal KxK matrix."""
    Z = rng.standard_normal((K, K))
    Q, R = np.linalg.qr(Z)
    d = np.diag(np.sign(np.diag(R)))
    d[d == 0] = 1.0
    return Q @ np.diag(d)


def identify_sign_restrictions(B, Sigma_u, K, lags, horizon, sign_matrix,
                                n_draws=500, max_attempts=20000, seed=123):
    """
    Sign-restriction identification (Arias–Rubio–Waggoner sampler).

    FIXED: einsum now correctly contracts the shock dimension
           (last axis of irf_u with the first axis of Q).
    """
    rng = np.random.default_rng(seed)
    P0 = cholesky(Sigma_u, lower=True)
    # irf_u[h, i, k] = response of variable i to reduced-form shock k
    irf_u = compute_irf_from_P(B, P0, K, lags, horizon)

    accepted = []
    attempts = 0
    while len(accepted) < n_draws and attempts < max_attempts:
        attempts += 1
        Q = _random_rotation(K, rng)
        # Structural IRF: rotate reduced-form shocks -> structural shocks.
        # irf_struct[h] = irf_u[h] @ Q  (contract shock dimension)
        irf_struct = np.einsum('hik,kj->hij', irf_u, Q)

        ok = True
        for i in range(K):
            for j in range(K):
                s = sign_matrix[i, j]
                if s != 0 and s * irf_struct[0, i, j] < 0:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            accepted.append(irf_struct)

    return np.array(accepted), len(accepted), attempts


def forecast_var(df, B, lags, horizon=10):
    K = df.shape[1]
    hist = df.values.copy()
    forecasts = []
    for _ in range(horizon):
        x = np.ones((1, 1))
        for i in range(1, lags + 1):
            x = np.hstack([x, hist[-i].reshape(1, -1)])
        yhat = (x @ B).flatten()
        forecasts.append(yhat)
        hist = np.vstack([hist, yhat])
    return np.array(forecasts)


def rolling_irf(df, lags, window, horizon, step, identification='cholesky',
                sign_matrix=None, n_draws_sign=200):
    K = df.shape[1]
    results, ends = [], []
    n = len(df)
    for start in range(0, n - window + 1, step):
        sub = df.iloc[start:start + window]
        try:
            B, _, Sigma_u, _, _ = estimate_var_ols(sub, lags)
            if identification == 'cholesky':
                P = identify_cholesky(Sigma_u)
                irf = compute_irf_from_P(B, P, K, lags, horizon)
            elif identification == 'longrun':
                P, _ = identify_longrun(B, Sigma_u, K, lags)
                irf = compute_irf_from_P(B, P, K, lags, horizon)
            elif identification == 'sign' and sign_matrix is not None:
                acc, n_acc, _ = identify_sign_restrictions(
                    B, Sigma_u, K, lags, horizon, sign_matrix,
                    n_draws=max(50, n_draws_sign // 4),
                    max_attempts=5000)
                if n_acc == 0:
                    continue
                irf = acc.mean(axis=0)
            else:
                continue
            results.append(irf)
            ends.append(sub.index[-1] if hasattr(sub.index, '__getitem__')
                         else start + window - 1)
        except Exception:
            continue
    return ends, np.array(results)


def lag_order_selection(df, max_lags=8):
    results = []
    for p in range(1, max_lags + 1):
        try:
            _, resid, Sigma_u, _, _ = estimate_var_ols(df, p)
            T = len(resid)
            K = df.shape[1]
            det_sigma = np.linalg.det(Sigma_u)
            if det_sigma <= 0:
                continue
            log_det = np.log(det_sigma)
            aic = log_det + 2 * (K**2 * p + K) / T
            bic = log_det + np.log(T) * (K**2 * p + K) / T
            hq = log_det + 2 * np.log(np.log(T)) * (K**2 * p + K) / T
            results.append({'lag': p, 'AIC': aic, 'BIC': bic, 'HQ': hq,
                            'log_det': log_det})
        except Exception:
            continue
    return pd.DataFrame(results)


def run_adf_tests(df):
    out = []
    for col in df.columns:
        try:
            res = adfuller(df[col].dropna(), autolag='AIC')
            out.append({
                'Variable': col,
                'ADF Statistic': res[0],
                'p-value': res[1],
                'Lags Used': res[2],
                'Conclusion': 'Stationary' if res[1] < 0.05 else 'Unit Root'
            })
        except Exception:
            out.append({'Variable': col, 'ADF Statistic': np.nan,
                        'p-value': np.nan, 'Lags Used': np.nan,
                        'Conclusion': 'Error'})
    return pd.DataFrame(out)


def residual_diagnostics(resid, lags=10):
    lb_results = []
    for i in range(resid.shape[1]):
        lb = acorr_ljungbox(resid[:, i], lags=[lags], return_df=True)
        lb_results.append({
            'Variable': i + 1,
            'LB Statistic': lb['lb_stat'].iloc[0],
            'p-value': lb['lb_pvalue'].iloc[0]
        })
    return {'ljung_box': pd.DataFrame(lb_results)}


# ============================================================
# TUTORIAL
# ============================================================
def render_tutorial():
    st.markdown("## 📚 Tutorial — How to Use This Application")
    st.markdown("""
    <div class="callout">
    <b>Welcome!</b> This studio walks you through SVAR modelling end-to-end: 
    from data → diagnostics → identification → IRFs → FEVD → forecasts → evaluation. 
    Read the sections below in order on first use.
    </div>
    """, unsafe_allow_html=True)

    with st.expander("🎯 What is a SVAR? (Foundations)", expanded=False):
        st.markdown(r"""
        A **VAR(p)** models each variable on its own lags and lags of the others:

        $$Y_t = c + A_1 Y_{t-1} + \cdots + A_p Y_{t-p} + u_t, \quad u_t \sim (0,\Sigma_u)$$

        A **SVAR** recovers structural shocks $\varepsilon_t$ (orthogonal, interpretable):

        $$A_0 Y_t = c + A_1 Y_{t-1} + \cdots + A_p Y_{t-p} + \varepsilon_t, \quad \varepsilon_t \sim (0,I)$$

        Because $u_t = A_0^{-1}\varepsilon_t$, the impact matrix $P = A_0^{-1}$ must be identified
        from $\Sigma_u = P P'$. With $K(K-1)/2$ unknowns, we need $K(K-1)/2$ restrictions.
        """)

    with st.expander("📂 Step 1 — Load data", expanded=False):
        st.markdown("""
        - **Sample data** — simulated 3-variable DGP (GDP growth, Inflation, Interest).
          You know the ground truth, so you can validate estimates.
        - **CSV upload** — first column date/index (optional), rest numeric.
        - ≥ 50 observations, no missing values.
        """)

    with st.expander("🔍 Step 2 — Pre-estimation diagnostics", expanded=False):
        st.markdown("""
        - **ADF tests** — all series should be stationary (p < 0.05).
        - **Lag selection** — AIC liberal, BIC strict, HQ intermediate.
        - **Granger causality** — a quick screening of predictive content.
        """)

    with st.expander("📈 Step 3 — Identification (the core of SVAR)", expanded=False):
        st.markdown(r"""
        Three identification schemes are implemented:

        **1. Recursive (Cholesky) — short-run restrictions**  
        Impact matrix $P$ is lower-triangular. The first variable reacts only to its
        own shock contemporaneously; the last reacts to all shocks. *Ordering matters!*

        **2. Long-run (Blanchard–Quah)**  
        The long-run impact matrix $C(1) = (I - \sum A_i)^{-1} P$ is lower-triangular.
        The first shock has **no permanent** effect on the last variable.

        **3. Sign restrictions (Arias-Rubio-Waggoner)**  
        Draw random orthogonal rotations, keep those whose IRFs satisfy your sign
        pattern. Results are **set-identified** — report the *set* (median + percentiles).

        | Scheme | Restriction type | Unique? | Example use |
        |--------|------------------|---------|-------------|
        | Cholesky | Short-run zeros | Yes | Small macro VARs |
        | B–Q | Long-run zeros | Yes | Demand vs supply |
        | Sign | Sign of responses | No | Monetary policy shocks |
        """)

    with st.expander("💥 Step 4 — IRFs, FEVD, rolling windows", expanded=False):
        st.markdown(r"""
        - **IRF** — effect of a 1-sd structural shock over horizons.
        - **FEVD** — how much of forecast-error variance of variable $i$
          at horizon $h$ is explained by shock $j$.
        - **Rolling-window IRF** — re-estimate on overlapping windows to detect
          structural change.
        """)

    with st.expander("🔮 Step 5 — Forecasting & evaluation", expanded=False):
        st.markdown(r"""
        VAR forecasts are iterative.

        | Metric | Formula | Ideal |
        |--------|---------|-------|
        | RMSE   | $\sqrt{\tfrac1H\sum e_h^2}$ | Small |
        | MAE    | $\tfrac1H\sum |e_h|$ | Small |
        | Theil U | RMSE(VAR) / RMSE(random walk) | < 1 |

        **Theil U < 1** ⇒ VAR beats the random-walk benchmark.
        """)

    with st.expander("🎓 Suggested workflow", expanded=False):
        st.markdown("""
        1. Load data → inspect plot & correlation
        2. Run ADF tests → difference if needed
        3. Lag selection → choose by BIC (default)
        4. Estimate → verify stability & Ljung-Box
        5. Choose identification (Cholesky / Long-run / Sign)
        6. Interpret IRFs + FEVD
        7. Run rolling-window IRFs to assess stability
        8. Backtest forecasts with Theil U
        9. Write up identification assumptions explicitly!
        """)


def build_sign_matrix_ui(var_names):
    K = len(var_names)
    st.markdown("**Sign restriction matrix** (row = response, col = shock). "
                "Use `+1`, `-1`, or `0` (unconstrained).")
    default = np.eye(K, dtype=int)
    sign_df = pd.DataFrame(default,
                           index=[f"Resp: {v}" for v in var_names],
                           columns=[f"Shock: {v}" for v in var_names])
    edited = st.data_editor(
        sign_df, key="sign_matrix_editor",
        column_config={
            c: st.column_config.SelectboxColumn(
                c, options=[-1, 0, 1], default=0, required=True)
            for c in sign_df.columns
        },
        use_container_width=True
    )
    return edited.astype(int).clip(-1, 1).values


# ============================================================
# MAIN
# ============================================================
def main():
    st.markdown("# 📊 SVAR Analysis Studio")
    st.markdown("*Comprehensive teaching tool for Structural VAR analysis*")
    st.markdown("---")

    with st.sidebar:
        st.markdown("### ⚙️ Control Panel")
        st.markdown("---")
        data_source = st.radio(
            "📂 Data source",
            ["Sample simulated data", "Upload CSV"]
        )
        df = None
        if data_source == "Sample simulated data":
            n_obs = st.slider("Sample size", 100, 500, 200, 50)
            df = generate_sample_data(n=n_obs)
            st.success(f"✅ {n_obs} obs × 3 vars")
        else:
            uploaded = st.file_uploader("Upload CSV", type=['csv'])
            if uploaded is not None:
                try:
                    df = pd.read_csv(uploaded)
                    if df.shape[1] > 0 and not np.issubdtype(df.iloc[:, 0].dtype, np.number):
                        df = df.set_index(df.columns[0])
                    df = df.select_dtypes(include=[np.number]).dropna()
                    st.success(f"✅ {df.shape[0]}×{df.shape[1]}")
                except Exception as e:
                    st.error(f"Error: {e}")

        if df is not None:
            st.markdown("---")
            st.markdown("### 🔧 Model settings")
            all_vars = list(df.columns)
            selected_vars = st.multiselect(
                "Variables (order matters for Cholesky / B–Q)",
                all_vars,
                default=all_vars[:min(3, len(all_vars))]
            )
            if len(selected_vars) >= 2:
                max_lag = st.slider("Max lag to consider", 1, 12, 8)
                chosen_lag = st.slider("Lag order (p)", 1, max_lag, 2)
                horizon = st.slider("IRF / Forecast horizon", 5, 40, 20)
                n_boot = st.select_slider(
                    "Bootstrap replications",
                    options=[50, 100, 200, 500], value=200)
            else:
                selected_vars, chosen_lag, horizon, n_boot = [], 2, 20, 200
                max_lag = 8

        st.markdown("---")
        st.caption("🎓 SVAR Studio — Extended")

    tabs = st.tabs([
        "🎓 Tutorial", "📂 Data", "🔍 Diagnostics", "📈 Estimation",
        "💥 IRF", "📊 FEVD", "🔄 Rolling IRF", "🔮 Forecasting", "📏 Evaluation"
    ])

    with tabs[0]:
        render_tutorial()

    if df is None or len(selected_vars) < 2:
        for tab in tabs[1:]:
            with tab:
                st.info("👈 Load data and select ≥ 2 variables in the sidebar.")
        return

    model_df = df[selected_vars].dropna()
    K = model_df.shape[1]

    # ---------- DATA ----------
    with tabs[1]:
        st.markdown("## 📂 Data Overview")
        c1, c2, c3 = st.columns(3)
        c1.metric("Observations", model_df.shape[0])
        c2.metric("Variables", K)
        c3.metric("Ordering", " → ".join(selected_vars))
        st.dataframe(model_df.head(10), use_container_width=True)
        st.markdown("### Summary")
        st.dataframe(model_df.describe().T, use_container_width=True)
        fig, ax = plt.subplots(figsize=(12, 5))
        for col in model_df.columns:
            ax.plot(model_df.index, model_df[col], label=col, linewidth=1.8)
        ax.legend(); ax.grid(alpha=0.3)
        st.pyplot(fig); plt.close()
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(model_df.corr(), annot=True, cmap='Blues', fmt='.2f', ax=ax)
        st.pyplot(fig); plt.close()

    # ---------- DIAGNOSTICS ----------
    with tabs[2]:
        st.markdown("## 🔍 Pre-Estimation Diagnostics")
        st.markdown("### ADF stationarity tests")
        adf = run_adf_tests(model_df)
        st.dataframe(adf, use_container_width=True)
        if (adf['Conclusion'] == 'Unit Root').any():
            st.markdown('<div class="warning-callout">⚠️ Some series non-stationary — consider differencing.</div>',
                        unsafe_allow_html=True)
        else:
            st.markdown('<div class="success-callout">✅ All series stationary.</div>',
                        unsafe_allow_html=True)

        st.markdown("### Lag order selection")
        if st.button("Run lag selection"):
            with st.spinner("Computing AIC/BIC/HQ..."):
                lag_table = lag_order_selection(model_df, max_lags=max_lag)
            st.dataframe(lag_table.style.highlight_min(
                subset=['AIC', 'BIC', 'HQ'], color='#bbf7d0'),
                use_container_width=True)
            st.markdown(f"""
            <div class="callout">
            Best lag: AIC = {int(lag_table.loc[lag_table['AIC'].idxmin(),'lag'])}, 
            BIC = {int(lag_table.loc[lag_table['BIC'].idxmin(),'lag'])}, 
            HQ = {int(lag_table.loc[lag_table['HQ'].idxmin(),'lag'])}.
            </div>""", unsafe_allow_html=True)

        st.markdown("### Granger causality")
        gc_var = st.selectbox("Cause (X)", model_df.columns, index=0)
        gc_eff = st.selectbox("Effect (Y)", model_df.columns,
                              index=min(1, K-1))
        if st.button("Run Granger test"):
            try:
                gc = grangercausalitytests(
                    model_df[[gc_eff, gc_var]].dropna(),
                    maxlag=chosen_lag, verbose=False)
                pv = [gc[l][0]['ssr_ftest'][1] for l in range(1, chosen_lag+1)]
                st.dataframe(pd.DataFrame({'Lag': range(1, chosen_lag+1), 'p': pv}),
                             use_container_width=True)
                if min(pv) < 0.05:
                    st.success(f"✅ {gc_var} Granger-causes {gc_eff}")
                else:
                    st.info("ℹ️ No significant Granger causality.")
            except Exception as e:
                st.error(f"Failed: {e}")

    # ---------- ESTIMATION ----------
    with tabs[3]:
        st.markdown("## 📈 VAR Estimation & Diagnostics")
        B, resid, Sigma_u, X, Y = estimate_var_ols(model_df, chosen_lag)
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("### Reduced-form coefficients")
            labels = ['const'] + [f'L{i}.{v}' for i in range(1, chosen_lag+1)
                                   for v in model_df.columns]
            st.dataframe(pd.DataFrame(B, index=labels, columns=model_df.columns).round(4),
                         use_container_width=True)
        with col2:
            st.markdown("### Σ_u")
            st.dataframe(pd.DataFrame(Sigma_u, index=model_df.columns,
                                       columns=model_df.columns).round(4),
                         use_container_width=True)

        st.markdown("### Stability")
        comp = companion_matrix(B, K, chosen_lag)
        eig = np.linalg.eigvals(comp)
        if np.all(np.abs(eig) < 1):
            st.markdown(f'<div class="success-callout">✅ Stable (max |λ| = {np.abs(eig).max():.4f})</div>',
                        unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="warning-callout">⚠️ Unstable (max |λ| = {np.abs(eig).max():.4f})</div>',
                        unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5, 5))
        th = np.linspace(0, 2*np.pi, 200)
        ax.plot(np.cos(th), np.sin(th), 'k--')
        ax.scatter(eig.real, eig.imag, color='#3b82f6', s=80)
        ax.axhline(0, color='gray'); ax.axvline(0, color='gray')
        ax.set_aspect('equal'); ax.set_title("Eigenvalues"); ax.grid(alpha=0.3)
        st.pyplot(fig); plt.close()

        st.markdown("### Residual diagnostics (Ljung-Box)")
        lb = residual_diagnostics(resid, lags=10)['ljung_box'].copy()
        lb['Variable'] = [model_df.columns[i] for i in lb['Variable']-1]
        st.dataframe(lb.round(4), use_container_width=True)
        if (lb['p-value'] > 0.05).all():
            st.markdown('<div class="success-callout">✅ No significant autocorrelation</div>',
                        unsafe_allow_html=True)
        else:
            st.markdown('<div class="warning-callout">⚠️ Residual autocorrelation — add lags</div>',
                        unsafe_allow_html=True)

    # ---------- IRF ----------
    with tabs[4]:
        st.markdown("## 💥 Impulse Response Functions")
        ident = st.radio("Identification scheme",
                         ["Cholesky (recursive)", "Long-run (Blanchard–Quah)",
                          "Sign restrictions"],
                         horizontal=True)
        sign_matrix = None
        n_draws_sign = 500
        if ident == "Sign restrictions":
            st.markdown('<div class="callout">'
                        'Sign restrictions are <b>set-identified</b>: we report '
                        'the <i>set</i> of IRFs satisfying your restrictions '
                        '(median + 5/95 percentile bands).'
                        '</div>', unsafe_allow_html=True)
            sign_matrix = build_sign_matrix_ui(list(model_df.columns))
            n_draws_sign = st.slider("Accepted sign-restricted draws",
                                      100, 2000, 500, 100)

        if st.button("🚀 Compute IRFs"):
            with st.spinner("Running..."):
                B, resid, Sigma_u, _, _ = estimate_var_ols(model_df, chosen_lag)

                if ident == "Cholesky (recursive)":
                    P = identify_cholesky(Sigma_u)
                    irf_point = compute_irf_from_P(B, P, K, chosen_lag, horizon)
                    rng = np.random.default_rng(42)
                    n = len(model_df)
                    boot = []
                    for _ in range(n_boot):
                        idx = rng.integers(0, n, n)
                        try:
                            Bb, _, Sb, _, _ = estimate_var_ols(
                                model_df.iloc[idx].reset_index(drop=True), chosen_lag)
                            Pb = identify_cholesky(Sb)
                            boot.append(compute_irf_from_P(Bb, Pb, K, chosen_lag, horizon))
                        except Exception:
                            continue
                    boot = np.array(boot)
                    lo = np.percentile(boot, 2.5, axis=0)
                    hi = np.percentile(boot, 97.5, axis=0)
                    _plot_irf_grid(irf_point, lo, hi, model_df.columns,
                                   "Cholesky IRF with 95% bootstrap bands")
                    st.session_state['fevd_irf'] = irf_point
                    st.session_state['fevd_boot'] = boot

                elif ident == "Long-run (Blanchard–Quah)":
                    P, C1 = identify_longrun(B, Sigma_u, K, chosen_lag)
                    irf_point = compute_irf_from_P(B, P, K, chosen_lag, horizon)
                    st.markdown("### Long-run impact matrix C(1)")
                    st.dataframe(pd.DataFrame(C1, index=model_df.columns,
                                               columns=model_df.columns).round(4),
                                 use_container_width=True)
                    st.caption("Lower-triangular: shock j has no long-run effect on "
                               "variable i < j (Cholesky of Ω).")
                    rng = np.random.default_rng(42)
                    n = len(model_df)
                    boot = []
                    for _ in range(n_boot):
                        idx = rng.integers(0, n, n)
                        try:
                            Bb, _, Sb, _, _ = estimate_var_ols(
                                model_df.iloc[idx].reset_index(drop=True), chosen_lag)
                            Pb, _ = identify_longrun(Bb, Sb, K, chosen_lag)
                            boot.append(compute_irf_from_P(Bb, Pb, K, chosen_lag, horizon))
                        except Exception:
                            continue
                    boot = np.array(boot)
                    lo = np.percentile(boot, 2.5, axis=0)
                    hi = np.percentile(boot, 97.5, axis=0)
                    _plot_irf_grid(irf_point, lo, hi, model_df.columns,
                                   "Blanchard–Quah IRF with 95% bands")
                    st.session_state['fevd_irf'] = irf_point
                    st.session_state['fevd_boot'] = boot

                else:  # Sign restrictions
                    acc, n_acc, n_att = identify_sign_restrictions(
                        B, Sigma_u, K, chosen_lag, horizon, sign_matrix,
                        n_draws=n_draws_sign, max_attempts=20000, seed=7)
                    if n_acc == 0:
                        st.markdown('<div class="danger-callout">❌ '
                                    'No draws satisfied the sign restrictions. '
                                    'Loosen restrictions or try different signs.</div>',
                                    unsafe_allow_html=True)
                    else:
                        st.success(f"✅ Accepted {n_acc} / {n_att} rotations "
                                   f"({n_acc/n_att*100:.2f}%).")
                        med = np.median(acc, axis=0)
                        lo = np.percentile(acc, 5, axis=0)
                        hi = np.percentile(acc, 95, axis=0)
                        _plot_irf_grid(med, lo, hi, model_df.columns,
                                       "Sign-restricted IRF (median + 90% band)")
                        st.session_state['fevd_irf'] = med
                        st.session_state['fevd_boot'] = acc

        st.markdown("---")
        st.caption("**Note on ordering:** the variable list order is the "
                   "identification order. With Cholesky the first variable is most "
                   "exogenous; with B–Q the first shock has no long-run effect on "
                   "the last variable.")

    # ---------- FEVD ----------
    with tabs[5]:
        st.markdown("## 📊 Forecast Error Variance Decomposition")
        if 'fevd_irf' not in st.session_state:
            st.info("Run IRF computation in the **💥 IRF** tab first.")
        else:
            irf_point = st.session_state['fevd_irf']
            boot = st.session_state.get('fevd_boot', None)
            fevd_point = compute_fevd(irf_point)
            fevd_lo = fevd_hi = None
            if boot is not None and len(boot) > 10:
                fevd_boot = np.array([compute_fevd(b) for b in boot])
                fevd_lo = np.percentile(fevd_boot, 5, axis=0)
                fevd_hi = np.percentile(fevd_boot, 95, axis=0)
            h_sel = st.select_slider("Horizon", options=list(range(1, horizon+1)),
                                     value=min(10, horizon))
            st.markdown(f"### FEVD at horizon h = {h_sel} (%)")
            df_fevd = pd.DataFrame((fevd_point[h_sel-1] * 100).round(2),
                                   index=[f"Resp: {v}" for v in model_df.columns],
                                   columns=[f"Shock: {v}" for v in model_df.columns])
            st.dataframe(df_fevd, use_container_width=True)

            if fevd_lo is not None:
                st.markdown("### FEVD with 90% bootstrap bands")
                rows = []
                for i in range(K):
                    for j in range(K):
                        rows.append({
                            'Response': model_df.columns[i],
                            'Shock': model_df.columns[j],
                            'Point (%)': round(fevd_point[h_sel-1, i, j]*100, 2),
                            '90% lower (%)': round(fevd_lo[h_sel-1, i, j]*100, 2),
                            '90% upper (%)': round(fevd_hi[h_sel-1, i, j]*100, 2),
                        })
                st.dataframe(pd.DataFrame(rows), use_container_width=True)

            st.markdown("### FEVD stacked bars across horizons")
            fig, axes = plt.subplots(K, 1, figsize=(10, 2.8*K), sharex=True)
            if K == 1: axes = [axes]
            colors = plt.cm.tab10(np.linspace(0, 1, K))
            for i in range(K):
                ax = axes[i]
                bottoms = np.zeros(horizon)
                for j in range(K):
                    vals = fevd_point[:, i, j] * 100
                    ax.bar(range(horizon), vals, bottom=bottoms,
                           color=colors[j], label=model_df.columns[j], width=0.8)
                    bottoms += vals
                ax.set_ylabel(f"{model_df.columns[i]} (% var.)")
                ax.set_ylim(0, 100); ax.grid(alpha=0.3)
                ax.legend(loc='upper right', fontsize=8)
            axes[-1].set_xlabel("Horizon")
            plt.tight_layout(); st.pyplot(fig); plt.close()

    # ---------- ROLLING IRF ----------
    with tabs[6]:
        st.markdown("## 🔄 Rolling-Window IRF")
        st.markdown('<div class="callout">Re-estimate the SVAR on overlapping windows. '
                    'Diverging IRFs across windows suggest <b>structural change</b>.</div>',
                    unsafe_allow_html=True)
        col1, col2, col3 = st.columns(3)
        with col1:
            max_win = max(chosen_lag*4 + 1, len(model_df) - chosen_lag - 1)
            window = st.number_input("Window size (obs)",
                                     min_value=max(chosen_lag*4, 20),
                                     max_value=max_win,
                                     value=min(80, max_win))
        with col2:
            step = st.number_input("Step size", min_value=1,
                                   max_value=max(1, len(model_df)//10), value=5)
        with col3:
            roll_ident = st.selectbox("Identification",
                                      ["Cholesky", "Long-run (B–Q)"])
        shock_var = st.selectbox("Shock variable", model_df.columns, index=0)
        resp_var = st.selectbox("Response variable", model_df.columns,
                                index=min(1, K-1))

        if st.button("Compute rolling IRFs"):
            with st.spinner("Rolling..."):
                ident_key = 'cholesky' if roll_ident.startswith("Cholesky") else 'longrun'
                ends, irfs = rolling_irf(model_df, chosen_lag, int(window),
                                         horizon, int(step),
                                         identification=ident_key)
            if len(irfs) == 0:
                st.error("Not enough windows or too many estimation failures.")
            else:
                j = list(model_df.columns).index(shock_var)
                i = list(model_df.columns).index(resp_var)
                stacked = irfs[:, :, i, j]
                st.success(f"Estimated {len(irfs)} rolling windows.")
                fig, ax = plt.subplots(figsize=(11, 6))
                cmap = plt.cm.viridis(np.linspace(0.1, 0.9, len(stacked)))
                for w, trace in enumerate(stacked):
                    ax.plot(range(horizon), trace, color=cmap[w],
                            linewidth=1.5, alpha=0.75,
                            label=str(ends[w])[:10] if hasattr(ends[w], 'strftime')
                            else str(ends[w]))
                ax.axhline(0, color='red', linestyle='--', linewidth=0.8)
                ax.set_xlabel("Horizon"); ax.set_ylabel("Response")
                ax.set_title(f"Rolling IRF: {shock_var} shock → {resp_var}")
                ax.grid(alpha=0.3)
                handles, labels = ax.get_legend_handles_labels()
                n_leg = min(8, len(labels))
                step_leg = max(1, len(labels)//n_leg)
                ax.legend(handles[::step_leg], labels[::step_leg],
                          title="Window end", fontsize=8, loc='best')
                st.pyplot(fig); plt.close()

                h_pick = st.select_slider("Summarise at horizon h",
                                          options=list(range(horizon)),
                                          value=min(4, horizon-1))
                st.markdown(f"### Response at horizon {h_pick} by window")
                summary = pd.DataFrame({
                    'Window end': [str(e)[:10] for e in ends],
                    'Response': stacked[:, h_pick]
                })
                st.dataframe(summary.round(4), use_container_width=True)

    # ---------- FORECASTING ----------
    with tabs[7]:
        st.markdown("## 🔮 Out-of-Sample Forecasting")
        fh = st.slider("Forecast horizon", 1, 40, 10, key="fc_h")
        if st.button("Generate forecast"):
            B, _, _, _, _ = estimate_var_ols(model_df, chosen_lag)
            fc = forecast_var(model_df, B, chosen_lag, horizon=fh)
            if isinstance(model_df.index, pd.DatetimeIndex):
                try:
                    freq = pd.infer_freq(model_df.index) or 'QE'
                except Exception:
                    freq = 'QE'
                fc_idx = pd.date_range(start=model_df.index[-1],
                                       periods=fh+1, freq=freq)[1:]
            else:
                fc_idx = range(len(model_df), len(model_df)+fh)
            fc_df = pd.DataFrame(fc, columns=model_df.columns, index=fc_idx)
            st.dataframe(fc_df.round(4), use_container_width=True)
            fig, axes = plt.subplots(K, 1, figsize=(11, 2.8*K))
            if K == 1: axes = [axes]
            for i, ax in enumerate(axes):
                ax.plot(model_df.index[-40:], model_df.iloc[-40:, i],
                        color='#1e3a8a', label='Historical')
                ax.plot(fc_idx, fc[:, i], color='#ef4444', linestyle='--',
                        marker='o', markersize=4, label='Forecast')
                ax.set_title(f"{model_df.columns[i]}", fontweight='bold')
                ax.legend(); ax.grid(alpha=0.3)
            plt.tight_layout(); st.pyplot(fig); plt.close()
            st.download_button("⬇️ Download forecast CSV",
                               fc_df.to_csv().encode('utf-8'),
                               file_name="svar_forecast.csv", mime="text/csv")

    # ---------- EVALUATION ----------
    with tabs[8]:
        st.markdown("## 📏 Forecast Evaluation vs Random Walk")
        st.markdown('<div class="callout">Expanding-window backtest: at each step, '
                    'estimate the VAR on past data, forecast h-steps ahead, compare '
                    'with the random-walk (last value) benchmark. Theil U &lt; 1 '
                    'favours the VAR.</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            eval_h = st.slider("Evaluation horizon", 1, 12, 1)
        with c2:
            max_n_eval = max(1, len(model_df) - chosen_lag - 10)
            n_eval = st.slider("Number of evaluation points",
                               20 if max_n_eval > 20 else 1,
                               max_n_eval,
                               min(60, max_n_eval))
        if st.button("Run forecast evaluation"):
            n = len(model_df)
            start_train = n - n_eval - eval_h
            if start_train < max(chosen_lag*4, 20):
                st.error("Not enough data for the requested evaluation.")
            else:
                errs_var, errs_rw = [], []
                with st.spinner("Backtesting..."):
                    for t in range(start_train, n - eval_h):
                        train = model_df.iloc[:t]
                        try:
                            Bb, _, _, _, _ = estimate_var_ols(train, chosen_lag)
                            fc = forecast_var(train, Bb, chosen_lag, horizon=eval_h)
                            actual = model_df.iloc[t:t+eval_h].values
                            errs_var.append(fc - actual)
                            last = train.values[-1]
                            rw = np.tile(last, (eval_h, 1))
                            errs_rw.append(rw - actual)
                        except Exception:
                            continue
                if not errs_var:
                    st.error("All backtest replications failed.")
                    return
                errs_var = np.array(errs_var)
                errs_rw = np.array(errs_rw)

                rmse_var = np.sqrt((errs_var**2).mean(axis=(0, 1)))
                rmse_rw = np.sqrt((errs_rw**2).mean(axis=(0, 1)))
                mae_var = np.abs(errs_var).mean(axis=(0, 1))
                mae_rw = np.abs(errs_rw).mean(axis=(0, 1))
                theil = rmse_var / np.maximum(rmse_rw, 1e-12)

                eval_df = pd.DataFrame({
                    'Variable': model_df.columns,
                    'RMSE (VAR)': rmse_var.round(4),
                    'RMSE (RW)': rmse_rw.round(4),
                    'MAE (VAR)': mae_var.round(4),
                    'MAE (RW)': mae_rw.round(4),
                    'Theil U': theil.round(3),
                    'Better': ['VAR' if u < 1 else ('RW' if u > 1 else 'Tie')
                               for u in theil]
                })
                st.dataframe(eval_df, use_container_width=True)

                lines = []
                for _, row in eval_df.iterrows():
                    if row['Theil U'] < 1:
                        lines.append(f"✅ **{row['Variable']}**: VAR beats RW "
                                     f"(Theil U = {row['Theil U']:.3f})")
                    else:
                        lines.append(f"⚠️ **{row['Variable']}**: RW beats VAR "
                                     f"(Theil U = {row['Theil U']:.3f})")
                st.markdown("\n\n".join(lines))

                fig, ax = plt.subplots(figsize=(10, 5))
                x = np.arange(K)
                w = 0.35
                ax.bar(x - w/2, rmse_var, w, label='VAR RMSE', color='#3b82f6')
                ax.bar(x + w/2, rmse_rw, w, label='RW RMSE', color='#f59e0b')
                ax.set_xticks(x)
                ax.set_xticklabels(model_df.columns, rotation=15)
                ax.set_ylabel("RMSE"); ax.set_title("RMSE: VAR vs Random Walk")
                ax.legend(); ax.grid(alpha=0.3, axis='y')
                st.pyplot(fig); plt.close()

                fig, ax = plt.subplots(figsize=(8, 4))
                colors = ['#10b981' if u < 1 else '#ef4444' for u in theil]
                ax.bar(model_df.columns, theil, color=colors)
                ax.axhline(1, color='black', linestyle='--', label='U = 1')
                ax.set_ylabel("Theil U"); ax.set_title("Theil U by variable")
                ax.legend(); ax.grid(alpha=0.3, axis='y')
                plt.xticks(rotation=15)
                st.pyplot(fig); plt.close()


def _plot_irf_grid(irf_point, lo, hi, columns, title):
    K = irf_point.shape[1]
    H = irf_point.shape[0]
    fig, axes = plt.subplots(K, K, figsize=(4*K, 3*K))
    if K == 1: axes = np.array([[axes]])
    for i in range(K):
        for j in range(K):
            ax = axes[i, j]
            ax.plot(irf_point[:, i, j], color='#1e3a8a', linewidth=2)
            ax.fill_between(range(H), lo[:, i, j], hi[:, i, j],
                            color='#93c5fd', alpha=0.4)
            ax.axhline(0, color='red', linestyle='--', linewidth=0.8)
            ax.set_title(f"{columns[j]} → {columns[i]}",
                         fontsize=10, fontweight='bold')
            ax.grid(alpha=0.3)
        axes[i, 0].set_ylabel("Response")
    for j in range(K):
        axes[-1, j].set_xlabel("Horizon")
    fig.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


if __name__ == "__main__":
    main()