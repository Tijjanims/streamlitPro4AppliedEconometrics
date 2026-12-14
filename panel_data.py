"""
Panel Data Analysis Studio
===========================
An interactive teaching application for panel-data econometrics.

Features
--------
- Simulated & uploaded data
- Pooled OLS, Fixed Effects (within / LSDV), Random Effects (Swamy–Arora)
- Model diagnostics: F-test, Breusch–Pagan LM, Hausman, heteroskedasticity,
  serial correlation, cross-sectional dependence
- Robust (clustered) standard errors
- Prediction on new data & out-of-sample forecasting
- Rich tutorial tab

Run:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Optional: linearmodels (recommended)
try:
    from linearmodels.panel import PanelOLS, RandomEffects, PooledOLS
    from linearmodels.panel import compare as lm_compare
    HAS_LM = True
except Exception:
    HAS_LM = False

# ============================================================
# PAGE CONFIG + STYLES
# ============================================================
st.set_page_config(
    page_title="Panel Data Analysis Studio",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #f0f4f8 0%, #e6eef7 50%, #f5f7fa 100%);
    }
    .main .block-container {
        background: rgba(255,255,255,0.94);
        backdrop-filter: blur(10px);
        border-radius: 16px;
        padding: 2rem;
        box-shadow: 0 8px 32px rgba(0,0,0,0.08);
        border: 1px solid rgba(255,255,255,0.85);
    }
    h1, h2, h3 { color: #14532d !important; font-weight: 700 !important; }
    h1 {
        background: linear-gradient(135deg, #065f46 0%, #10b981 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    [data-testid="stSidebar"] {
        background: rgba(255,255,255,0.96);
        backdrop-filter: blur(10px);
        border-right: 1px solid rgba(16,185,129,0.15);
    }
    [data-testid="stSidebar"] * { color: #064e3b !important; }
    .stButton > button {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        color: white !important; border-radius: 10px; border: none;
        padding: 0.6rem 1.5rem; font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 12px rgba(16,185,129,0.30);
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(16,185,129,0.45);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px; background: rgba(236,253,245,0.7);
        padding: 8px; border-radius: 12px;
    }
    .stTabs [data-baseweb="tab"] {
        background: white; border-radius: 8px; padding: 10px 20px;
        font-weight: 600; color: #064e3b;
        border: 1px solid rgba(16,185,129,0.2);
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%) !important;
        color: white !important;
    }
    .stAlert { border-radius: 12px; border-left: 4px solid #10b981; }
    .stDataFrame {
        border-radius: 10px; overflow: hidden;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    }
    [data-testid="stMetricValue"] { color: #064e3b !important; font-weight: 700; }
    .callout {
        background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%);
        border-left: 4px solid #10b981;
        padding: 1rem 1.25rem; border-radius: 10px;
        margin: 1rem 0; color: #064e3b;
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
# SIMULATED DATA
# ============================================================
@st.cache_data
def simulate_panel(N=50, T=10, beta=(1.5, -0.8, 0.6), sigma_u=1.0,
                   sigma_e=0.8, seed=42):
    """
    Balanced panel DGP with a correlated random effect.

        y_it = beta1*x1 + beta2*x2 + beta3*x3 + u_i + e_it
        u_i  ~ N(0, sigma_u^2)          # individual effect
        e_it ~ N(0, sigma_e^2)          # idiosyncratic error
        x1 is correlated with u_i (FE-preferred case),
        x2, x3 are exogenous.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(1, N + 1):
        u_i = rng.normal(0, sigma_u)
        # x1 depends on u_i -> endogeneity requires FE
        x1_base = 0.5 * u_i + rng.normal(0, 1, T)
        x2 = rng.normal(0, 1, T)
        x3 = 0.3 * np.arange(T) / max(T, 1) + rng.normal(0, 0.5, T)
        e = rng.normal(0, sigma_e, T)
        y = beta[0] * x1_base + beta[1] * x2 + beta[2] * x3 + u_i + e
        for t in range(T):
            rows.append({
                'entity': i,
                'time': 2000 + t,
                'y': y[t],
                'x1': x1_base[t],
                'x2': x2[t],
                'x3': x3[t],
            })
    df = pd.DataFrame(rows)
    return df


# ============================================================
# HELPERS
# ============================================================
def to_panel_index(df, entity_col, time_col):
    """Return df indexed by (entity, time)."""
    out = df.set_index([entity_col, time_col]).sort_index()
    return out


def _design(df, y_col, x_cols):
    """Build y vector and X matrix (with constant) from a panel-indexed df."""
    y = df[y_col].values.astype(float)
    X = df[x_cols].values.astype(float)
    X = np.column_stack([np.ones(len(X)), X])
    return y, X, ['const'] + list(x_cols)


def _entity_ids(df):
    return df.index.get_level_values(0)


def _demean(arr, groups):
    """Within-transform: subtract group means."""
    out = arr.copy().astype(float)
    for g in np.unique(groups):
        m = groups == g
        out[m] -= arr[m].mean(axis=0)
    return out


# -------------------- Pooled OLS --------------------
def est_pooled(df, y_col, x_cols):
    y, X, names = _design(df, y_col, x_cols)
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    n, k = X.shape
    s2 = (resid @ resid) / (n - k)
    cov = s2 * XtX_inv
    se = np.sqrt(np.diag(cov))
    tvals = beta / se
    pvals = 2 * (1 - stats.t.cdf(np.abs(tvals), df=n - k))
    r2 = 1 - (resid @ resid) / ((y - y.mean()) @ (y - y.mean()))
    return {
        'beta': beta, 'se': se, 't': tvals, 'p': pvals,
        'names': names, 'resid': resid, 'fitted': X @ beta,
        'r2': r2, 'n': n, 'k': k, 'cov': cov, 'y': y, 'X': X
    }


# -------------------- Fixed Effects (Within) --------------------
def est_fe_within(df, y_col, x_cols):
    y, X, names = _design(df, y_col, x_cols)
    groups = _entity_ids(df)
    # Demean y and X (drop constant column effect)
    y_w = _demean(y, groups)
    X_w = _demean(X, groups)
    # Drop the constant column (it becomes 0 after demeaning)
    X_w_no_const = X_w[:, 1:]
    XtX_inv = np.linalg.pinv(X_w_no_const.T @ X_w_no_const)
    beta_x = XtX_inv @ X_w_no_const.T @ y_w
    resid = y_w - X_w_no_const @ beta_x
    n = len(y_w)
    k = X_w_no_const.shape[1]
    n_groups = len(np.unique(groups))
    df_resid = n - n_groups - k
    s2 = (resid @ resid) / df_resid
    cov = s2 * XtX_inv
    se = np.sqrt(np.diag(cov))
    tvals = beta_x / se
    pvals = 2 * (1 - stats.t.cdf(np.abs(tvals), df=df_resid))
    # Recover intercept: alpha_i = ybar_i - xbar_i * beta
    alphas = {}
    df_raw = df.reset_index()
    for g, sub in df_raw.groupby(df_raw.columns[0]):
        ym = sub[y_col].mean()
        xm = sub[x_cols].mean().values
        alphas[g] = ym - xm @ beta_x
    # R2 within
    ssr = resid @ resid
    tss_w = y_w @ y_w
    r2_within = 1 - ssr / tss_w if tss_w > 0 else np.nan
    return {
        'beta': np.concatenate([[np.nan], beta_x]),  # first slot for const placeholder
        'se': np.concatenate([[np.nan], se]),
        't': np.concatenate([[np.nan], tvals]),
        'p': np.concatenate([[np.nan], pvals]),
        'names': ['(entity FE)'] + list(x_cols),
        'resid': resid, 'fitted': X_w_no_const @ beta_x,
        'r2': r2_within, 'n': n, 'k': k, 'n_groups': n_groups,
        'cov': cov, 'alphas': alphas,
        'y': y, 'X': X, 'y_w': y_w, 'X_w': X_w_no_const,
        'df_resid': df_resid
    }


# -------------------- Random Effects (Swamy–Arora) --------------------
def est_re_swamy_arora(df, y_col, x_cols, max_iter=200, tol=1e-8):
    y, X, names = _design(df, y_col, x_cols)
    groups = _entity_ids(df)
    n, k = X.shape
    n_groups = len(np.unique(groups))
    T_avg = n / n_groups

    # Step 1: within estimator -> sigma_e^2
    fe = est_fe_within(df, y_col, x_cols)
    resid_fe = fe['resid']
    df_fe = fe['df_resid']
    sigma2_e = (resid_fe @ resid_fe) / df_fe

    # Step 2: between estimator -> sigma_u^2
    between_rows = []
    for g in np.unique(groups):
        m = groups == g
        between_rows.append(np.r_[y[m].mean(), X[m, 1:].mean()])
    Bmat = np.array(between_rows)  # (n_groups, k)
    yb = Bmat[:, 0]
    Xb = np.column_stack([np.ones(len(Bmat)), Bmat[:, 1:]])
    XtX_inv = np.linalg.pinv(Xb.T @ Xb)
    beta_b = XtX_inv @ Xb.T @ yb
    resid_b = yb - Xb @ beta_b
    sigma2_b = (resid_b @ resid_b) / (len(yb) - k)
    # Swamy-Arora: sigma_u^2 = sigma_b^2 - sigma_e^2/T
    sigma2_u = max(sigma2_b - sigma2_e / T_avg, 0.0)

    # Step 3: GLS transform (theta)
    theta = 1 - np.sqrt(sigma2_e / (T_avg * sigma2_u + sigma2_e)) \
        if (T_avg * sigma2_u + sigma2_e) > 0 else 0.0

    # Quasi-demean
    y_star = y.copy()
    X_star = X.copy()
    for g in np.unique(groups):
        m = groups == g
        y_star[m] = y[m] - theta * y[m].mean()
        X_star[m] = X[m] - theta * X[m].mean(axis=0)

    XtX_inv = np.linalg.pinv(X_star.T @ X_star)
    beta = XtX_inv @ X_star.T @ y_star
    resid = y - X @ beta
    resid_star = y_star - X_star @ beta

    df_resid = n - k
    s2 = (resid_star @ resid_star) / df_resid
    cov = s2 * XtX_inv
    se = np.sqrt(np.diag(cov))
    tvals = beta / se
    pvals = 2 * (1 - stats.t.cdf(np.abs(tvals), df=df_resid))
    r2 = 1 - (resid @ resid) / ((y - y.mean()) @ (y - y.mean()))

    return {
        'beta': beta, 'se': se, 't': tvals, 'p': pvals,
        'names': names, 'resid': resid, 'fitted': X @ beta,
        'r2': r2, 'n': n, 'k': k, 'cov': cov,
        'sigma2_u': sigma2_u, 'sigma2_e': sigma2_e,
        'theta': theta, 'df_resid': df_resid,
        'y': y, 'X': X
    }


# -------------------- Diagnostics --------------------
def hausman_test(fe, re):
    """Hausman: compare FE and RE common-slope coefficients."""
    # FE: skip const placeholder (index 0 is NaN)
    b_fe = fe['beta'][1:]
    b_re = re['beta'][1:]
    V_fe = fe['cov']
    V_re = re['cov'][1:, 1:]
    diff = b_fe - b_re
    V_diff = V_fe - V_re
    try:
        stat = diff @ np.linalg.pinv(V_diff) @ diff
    except Exception:
        return np.nan, np.nan, None
    stat = float(stat)
    df = len(diff)
    # safeguard negative stat
    if stat < 0:
        stat = abs(stat)
    pval = 1 - stats.chi2.cdf(stat, df=df)
    return stat, pval, df


def f_test_fe(df, y_col, x_cols, pooled_res):
    """F-test for individual effects (pooled vs FE)."""
    fe = est_fe_within(df, y_col, x_cols)
    rss_p = pooled_res['resid'] @ pooled_res['resid']
    rss_f = fe['resid'] @ fe['resid']
    n = fe['n']
    n_groups = fe['n_groups']
    k = fe['k']
    df1 = n_groups - 1
    df2 = n - n_groups - k
    if df2 <= 0:
        return np.nan, np.nan
    F = ((rss_p - rss_f) / df1) / (rss_f / df2)
    p = 1 - stats.f.cdf(F, df1, df2)
    return F, p


def breusch_pagan_lm(df, y_col, x_cols, pooled_res):
    """
    Breusch–Pagan LM for random effects (Baltagi).
        LM = (nT / (2(T-1))) * [ (sum_i (sum_t e_it)^2 / sum_it e_it^2) - 1 ]^2
    """
    resid = pooled_res['resid']
    groups = _entity_ids(df)
    e = resid
    sum_e2 = e @ e
    sum_sq_by_group = 0.0
    for g in np.unique(groups):
        m = groups == g
        sum_sq_by_group += (e[m].sum()) ** 2
    n = len(e)
    n_groups = len(np.unique(groups))
    T = n / n_groups
    if T <= 1 or sum_e2 <= 0:
        return np.nan, np.nan
    LM = (n * T) / (2 * (T - 1)) * (sum_sq_by_group / sum_e2 - 1) ** 2
    p = 1 - stats.chi2.cdf(LM, df=1)
    return LM, p


def robust_cluster_se(df, model, y_col, x_cols, model_type):
    """
    Cluster-robust (by entity) sandwich SE for Pooled / FE / RE.
    Only pooled & FE are exact; RE is approximate.
    """
    y, X, names = _design(df, y_col, x_cols)
    groups = _entity_ids(df)
    beta = model['beta']
    if model_type == 'pooled':
        XtX_inv = np.linalg.pinv(X.T @ X)
        resid = y - X @ beta
        meat = np.zeros((X.shape[1], X.shape[1]))
        for g in np.unique(groups):
            m = groups == g
            Xi = X[m]
            ei = resid[m]
            s = Xi.T @ ei
            meat += np.outer(s, s)
        cov = XtX_inv @ meat @ XtX_inv
        # small-sample correction
        G = len(np.unique(groups))
        n = len(y)
        k = X.shape[1]
        cov *= (G / (G - 1)) * ((n - 1) / (n - k))
        return np.sqrt(np.diag(cov))
    elif model_type == 'fe':
        # use demeaned
        yw = model['y_w']
        Xw = model['X_w']
        XtX_inv = np.linalg.pinv(Xw.T @ Xw)
        resid = model['resid']
        meat = np.zeros((Xw.shape[1], Xw.shape[1]))
        for g in np.unique(groups):
            m = groups == g
            Xi = Xw[m]
            ei = resid[m]
            s = Xi.T @ ei
            meat += np.outer(s, s)
        cov = XtX_inv @ meat @ XtX_inv
        G = len(np.unique(groups))
        n = len(yw)
        k = Xw.shape[1]
        cov *= (G / (G - 1)) * ((n - 1) / (n - k))
        return np.concatenate([[np.nan], np.sqrt(np.diag(cov))])
    else:
        return model['se']


def test_heteroskedasticity(resid, groups):
    """
    Modified Wald test for groupwise heteroskedasticity (Greene 2000):
    compare variance across groups.
    """
    e2 = resid ** 2
    var_by_g = []
    sizes = []
    for g in np.unique(groups):
        m = groups == g
        var_by_g.append(e2[m].mean())
        sizes.append(m.sum())
    var_by_g = np.array(var_by_g)
    sizes = np.array(sizes)
    overall = e2.mean()
    if overall <= 0:
        return np.nan, np.nan
    # F-like statistic based on variance dispersion
    # Simpler: Levene's test across groups
    groups_list = [resid[groups == g] for g in np.unique(groups)]
    try:
        stat, p = stats.levene(*groups_list, center='mean')
    except Exception:
        return np.nan, np.nan
    return stat, p


def test_serial_correlation(resid, groups):
    """
    Wooldridge test for AR(1) serial correlation in FE panels:
    regress resid_it on resid_i,t-1 and test coefficient = -0.5
    (implemented via simple pooled AR(1) approximation here for teaching).
    """
    df = pd.DataFrame({'e': resid, 'g': groups})
    df['e_lag'] = df.groupby('g')['e'].shift(1)
    sub = df.dropna()
    if len(sub) < 5:
        return np.nan, np.nan
    X = np.column_stack([np.ones(len(sub)), sub['e_lag'].values])
    yv = sub['e'].values
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ yv
    r = yv - X @ b
    s2 = (r @ r) / (len(sub) - 2)
    cov = s2 * XtX_inv
    t = b[1] / np.sqrt(cov[1, 1])
    p = 2 * (1 - stats.t.cdf(np.abs(t), df=len(sub) - 2))
    return t, p


# ============================================================
# TUTORIAL
# ============================================================
def render_tutorial():
    st.markdown("## 📚 Tutorial — Panel Data Analysis Studio")
    st.markdown("""
    <div class="callout">
    <b>Welcome!</b> This studio teaches the three canonical panel estimators
    (Pooled OLS, Fixed Effects, Random Effects), how to choose between them,
    and how to validate, predict and forecast. Read the sections below in order.
    </div>
    """, unsafe_allow_html=True)

    with st.expander("🎯 Why panel data? What do the models mean?", expanded=False):
        st.markdown(r"""
        **Panel data** contain repeated observations on the same units
        (individuals, firms, countries) over time. They let us control for
        unobserved, time-invariant heterogeneity — the biggest advantage of
        panels over cross-sections.

        The canonical model is

        $$y_{it} = \beta_0 + \beta_1 x_{1,it} + \cdots + \beta_k x_{k,it} + u_i + e_{it}$$

        where $u_i$ is an **unobserved individual effect** and $e_{it}$ is
        the idiosyncratic error.

        **The three estimators treat $u_i$ differently:**

        | Estimator | Assumption on $u_i$ | Consistency | Use when |
        |-----------|---------------------|-------------|----------|
        | **Pooled OLS** | $u_i$ = 0 (or uncorrelated with X) | Under strict exogeneity | Homogeneous units |
        | **Fixed Effects (within)** | Free, may correlate with X | Always, given strict exogeneity | Unobserved heterogeneity likely correlated with regressors |
        | **Random Effects (GLS)** | $u_i \sim N(0,\sigma_u^2)$, independent of X | Requires **zero correlation with X** | If the RE assumption holds, RE is more efficient |
        """)

    with st.expander("📂 Step 1 — Load data", expanded=False):
        st.markdown("""
        Two options:

        1. **Simulated data** (recommended for first use)
           - Generates a balanced panel with *known* coefficients.
           - `x1` is deliberately **correlated with the individual effect**,
             so pooled OLS is biased and FE is the correct choice — this
             lets students see the bias explicitly.
           - `x2` and `x3` are exogenous.

        2. **CSV upload** — your file must include:
           - an **entity** column (integer or string ID),
           - a **time** column (year, quarter…),
           - a **dependent variable** (y),
           - one or more **explanatory variables**.
        """)

    with st.expander("🔧 Step 2 — Choose variables and estimator", expanded=False):
        st.markdown("""
        In the sidebar, select the **entity** and **time** columns, the
        **dependent** variable, and the **regressors**.

        Then pick one of:

        - **Pooled OLS** — baseline. Uses all variation, ignores $u_i$.
        - **Fixed Effects** — within transformation (demeans by entity).
          Cannot estimate time-invariant regressors (they get absorbed).
        - **Random Effects** — GLS transformation with parameter $\\theta$:
          quasi-demeans by $(1-\\theta)$ of the entity mean. Enables estimation
          of time-invariant regressors, but requires exogeneity of $u_i$.
        - **Hausman test** — automatic FE vs RE comparison.
        """)

    with st.expander("📈 Step 3 — Interpreting the output", expanded=False):
        st.markdown("""
        Every coefficient table has **Estimate, Std. Error, t-stat, p-value**.
        Interpretation is the same as OLS *except*:

        - **FE**: coefficients measure *within-entity* changes. A 1-unit rise
          in $x$ changes $y$ by $\\beta$ **within a given entity** over time.
        - **RE**: weighted average of within and between variation.
        - **Pooled**: conflates within and between variation — often biased
          when $u_i$ correlates with X.

        Fit statistics:
        - **R²** — reported for pooled/RE (overall), and **within-R²** for FE.
        - **σᵤ², σₑ², θ** — reported for RE; θ close to 1 ⇒ RE ≈ FE.
        """)

    with st.expander("🔍 Step 4 — Diagnostics", expanded=False):
        st.markdown(r"""
        | Test | Question | Decision |
        |------|----------|----------|
        | **F-test for FE** | Are the individual effects jointly zero? | If p<0.05, FE beats Pooled |
        | **Breusch–Pagan LM** | Is $\sigma_u^2 > 0$? | If p<0.05, RE beats Pooled |
        | **Hausman test** | Is $u_i$ correlated with X? | If p<0.05, use **FE**; else RE |
        | **Modified Wald / Levene** | Heteroskedasticity across entities? | If p<0.05, use robust SE |
        | **Wooldridge AR(1)** | Serially correlated errors? | If p<0.05, cluster SE |
        | **Cluster-robust SE** | Fix for het. + serial corr. | Always recommend with N>30 |
        """)

    with st.expander("🔮 Step 5 — Prediction & forecasting", expanded=False):
        st.markdown(r"""
        - **In-sample prediction**: $\hat y_{it} = \hat\beta_0 + \hat\beta' x_{it}$
          for pooled/RE; for FE, add the estimated entity effect
          $\hat\alpha_i = \bar y_i - \bar x_i'\hat\beta$.
        - **Out-of-sample forecast**: supply new covariate values for a future
          period and predict $\hat y$. For **FE**, the entity must exist in
          the estimation sample (we know its $u_i$); for **RE**, we assume
          $E(u_i | x)=0$ so $\hat y = \hat\beta_0 + \hat\beta'x$.
        - **Caveat**: forecasts for new entities under FE require an
          assumption about $u_i$ — we default to $\hat\alpha = 0$ (RE-like).
        """)

    with st.expander("🎓 Suggested workflow for students", expanded=False):
        st.markdown("""
        1. **Explore data** — summary stats, panel balance, plots.
        2. **Pooled OLS** — baseline and check coefficient signs.
        3. **FE** — compare with pooled. Change in magnitude indicates
           correlated effects.
        4. **RE** — compare θ. If θ ≈ 1, FE ≈ RE.
        5. **Hausman test** — decide FE vs RE.
        6. **Diagnostics** — BP-LM, F-test, heteroskedasticity, serial
           correlation.
        7. **Robust SE** — enable cluster-robust whenever serial
           correlation or heteroskedasticity is detected.
        8. **Prediction** — plot in-sample fit; forecast on new data.
        9. **Write up** — state the estimator, tests, and interpretation
           *within vs between* explicitly.
        """)


# ============================================================
# MAIN APP
# ============================================================
def main():
    st.markdown("# 📊 Panel Data Analysis Studio")
    st.markdown("*Interactive teaching tool for panel-data econometrics*")
    st.markdown("---")

    # ---------------- SIDEBAR ----------------
    with st.sidebar:
        st.markdown("### ⚙️ Control Panel")
        st.markdown("---")
        source = st.radio("📂 Data source",
                          ["Simulated panel", "Upload CSV"])

        df_raw = None
        if source == "Simulated panel":
            N = st.slider("Entities (N)", 20, 200, 50, 10)
            T = st.slider("Periods (T)", 5, 30, 10, 1)
            sigma_u = st.slider("σ_u (entity effect sd)", 0.0, 3.0, 1.0, 0.1)
            sigma_e = st.slider("σ_e (idiosyncratic sd)", 0.1, 3.0, 0.8, 0.1)
            df_raw = simulate_panel(N=N, T=T, sigma_u=sigma_u,
                                    sigma_e=sigma_e)
            st.success(f"✅ Simulated {N}×{T} = {N*T} obs")
        else:
            uploaded = st.file_uploader("Upload CSV", type=['csv'])
            if uploaded is not None:
                try:
                    df_raw = pd.read_csv(uploaded)
                    st.success(f"✅ {len(df_raw)} rows × {df_raw.shape[1]} cols")
                except Exception as e:
                    st.error(f"Error: {e}")

        st.markdown("---")
        st.markdown("### 🔧 Model setup")

        entity_col = time_col = y_col = None
        x_cols = []
        estimator = None
        use_robust = False
        if df_raw is not None:
            cols = list(df_raw.columns)
            entity_col = st.selectbox("Entity (panel) column", cols, index=0)
            time_col = st.selectbox(
                "Time column", cols,
                index=1 if len(cols) > 1 else 0)
            numeric_cols = df_raw.select_dtypes(include=[np.number]).columns.tolist()
            y_default = 'y' if 'y' in numeric_cols else numeric_cols[0]
            y_col = st.selectbox(
                "Dependent (y)", numeric_cols,
                index=numeric_cols.index(y_default))
            x_candidates = [c for c in numeric_cols if c != y_col]
            x_cols = st.multiselect(
                "Regressors (X)", x_candidates,
                default=x_candidates[:min(3, len(x_candidates))])
            if len(x_cols) > 0:
                estimator = st.radio(
                    "Estimator",
                    ["Pooled OLS", "Fixed Effects", "Random Effects",
                     "Hausman test (FE vs RE)"],
                    index=1)
                use_robust = st.checkbox(
                    "Cluster-robust standard errors",
                    value=False,
                    help="Cluster by entity — recommended in most applications.")

        st.markdown("---")
        st.caption("🎓 Panel Data Studio")

    # ---------------- TABS ----------------
    tabs = st.tabs([
        "🎓 Tutorial", "📂 Data", "📈 Estimation",
        "🔍 Diagnostics", "🔮 Prediction & Forecast"
    ])

    with tabs[0]:
        render_tutorial()

    if (df_raw is None or not x_cols or estimator is None):
        for t in tabs[1:]:
            with t:
                st.info("👈 Load data and select variables in the sidebar.")
        return

    # Prepare panel-indexed dataframe
    try:
        df = df_raw.dropna(subset=[entity_col, time_col, y_col] + x_cols).copy()
        df_panel = df.set_index([entity_col, time_col]).sort_index()
    except Exception as e:
        st.error(f"Panel preparation failed: {e}")
        return

    # ---------------- DATA TAB ----------------
    with tabs[1]:
        st.markdown("## 📂 Data Overview")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Obs (N·T)", len(df_panel))
        c2.metric("Entities (N)", df_panel.index.get_level_values(0).nunique())
        c3.metric("Periods (T, max)", df_panel.index.get_level_values(1).nunique())
        c4.metric("Balanced?",
                  "Yes" if df_panel.groupby(level=0).size().nunique() == 1
                  else "No")

        st.markdown("### Preview")
        st.dataframe(df.head(20), use_container_width=True)

        st.markdown("### Summary statistics")
        st.dataframe(df[[y_col] + x_cols].describe().T, use_container_width=True)

        st.markdown("### Distribution of the dependent variable")
        fig, ax = plt.subplots(figsize=(8, 3.5))
        sns.histplot(df[y_col], kde=True, ax=ax, color='#10b981')
        ax.set_title(f"Distribution of {y_col}")
        ax.grid(alpha=0.3)
        st.pyplot(fig); plt.close()

        st.markdown("### Within vs between variation (each regressor)")
        between = df.groupby(entity_col)[x_cols].mean()
        within = df[x_cols] - df.groupby(entity_col)[x_cols].transform('mean')
        var_tbl = pd.DataFrame({
            'Overall var': df[x_cols].var(),
            'Between var (entity means)': between.var(),
            'Within var': within.var(),
        }).round(4)
        st.dataframe(var_tbl, use_container_width=True)
        st.caption("High between-variance ⇒ FE loses information; "
                   "high within-variance ⇒ FE is informative.")

    # Estimate chosen model ONCE and cache in session
    # (We put estimates in session_state so Prediction tab reuses them.)
    key = (entity_col, time_col, y_col, tuple(x_cols), estimator, use_robust,
           len(df_panel), df_panel[y_col].sum())
    st.session_state.setdefault('_panel_key', None)
    if st.session_state['_panel_key'] != key:
        st.session_state['_panel_key'] = key
        st.session_state.pop('_panel_models', None)

    # ---------------- ESTIMATION TAB ----------------
    with tabs[2]:
        st.markdown(f"## 📈 Estimation — {estimator}")

        if st.button("🚀 Estimate model"):
            with st.spinner("Estimating..."):
                try:
                    pooled = est_pooled(df_panel, y_col, x_cols)
                except Exception as e:
                    st.error(f"Pooled failed: {e}")
                    pooled = None
                fe = re_ = None
                try:
                    fe = est_fe_within(df_panel, y_col, x_cols)
                except Exception as e:
                    st.warning(f"FE failed: {e}")
                try:
                    re_ = est_re_swamy_arora(df_panel, y_col, x_cols)
                except Exception as e:
                    st.warning(f"RE failed: {e}")
                st.session_state['_panel_models'] = {
                    'pooled': pooled, 'fe': fe, 're': re_,
                    'df_panel': df_panel
                }

        if '_panel_models' not in st.session_state:
            st.info("Click **Estimate model** to run the estimator.")
        else:
            models = st.session_state['_panel_models']
            pooled, fe, re_ = models['pooled'], models['fe'], models['re']

            if estimator == "Pooled OLS":
                show_model(pooled, "Pooled OLS", df_panel, x_cols,
                           robust=use_robust, model_type='pooled')
            elif estimator == "Fixed Effects":
                show_model(fe, "Fixed Effects (within)", df_panel, x_cols,
                           robust=use_robust, model_type='fe')
                st.markdown("### Estimated entity effects α_i")
                alpha_df = pd.DataFrame(
                    list(fe['alphas'].items()),
                    columns=['entity', 'alpha_i']
                ).round(4)
                st.dataframe(alpha_df.head(50), use_container_width=True)
                if len(alpha_df) > 50:
                    st.caption(f"Showing 50 of {len(alpha_df)} entities.")
            elif estimator == "Random Effects":
                show_model(re_, "Random Effects (Swamy–Arora)", df_panel,
                           x_cols, robust=False, model_type='re')
                st.markdown("### Variance components")
                vcomp = pd.DataFrame({
                    'Component': ['σ_u²', 'σ_e²', 'θ (quasi-demean)'],
                    'Estimate': [re_['sigma2_u'], re_['sigma2_e'], re_['theta']]
                }).round(4)
                st.dataframe(vcomp, use_container_width=True)
                st.caption("θ → 1 means RE close to FE; θ → 0 means RE close to Pooled.")
            else:  # Hausman test
                st.markdown("## Hausman Test — Fixed vs Random Effects")
                if fe is None or re_ is None:
                    st.error("Both FE and RE required.")
                else:
                    h, p, df_h = hausman_test(fe, re_)
                    if np.isnan(h):
                        st.error("Hausman test could not be computed "
                                 "(singular covariance).")
                    else:
                        st.markdown(f"**Hausman χ²({df_h}) = {h:.4f}, "
                                    f"p-value = {p:.4f}**")
                        if p < 0.05:
                            st.markdown("""
                            <div class="success-callout">
                            ✅ Reject H₀ at 5% — individual effects are
                            <b>correlated with the regressors</b>. Use
                            <b>Fixed Effects</b>.
                            </div>
                            """, unsafe_allow_html=True)
                        else:
                            st.markdown("""
                            <div class="callout">
                            ℹ️ Fail to reject H₀ — no evidence of correlation.
                            <b>Random Effects</b> is preferred (more efficient).
                            </div>
                            """, unsafe_allow_html=True)
                        # Side-by-side comparison
                        st.markdown("### Coefficient comparison")
                        comp = pd.DataFrame({
                            'FE': fe['beta'][1:],
                            'RE': re_['beta'][1:],
                            'FE - RE': fe['beta'][1:] - re_['beta'][1:],
                        }, index=x_cols).round(4)
                        st.dataframe(comp, use_container_width=True)

    # ---------------- DIAGNOSTICS TAB ----------------
    with tabs[3]:
        st.markdown("## 🔍 Diagnostics")
        if '_panel_models' not in st.session_state:
            st.info("First run **Estimate model** in the Estimation tab.")
        else:
            models = st.session_state['_panel_models']
            pooled, fe, re_ = models['pooled'], models['fe'], models['re']
            df_panel = models['df_panel']

            if st.button("🔬 Run all diagnostic tests"):
                st.session_state['_diag_run'] = True

            if st.session_state.get('_diag_run'):
                # 1. F-test for FE vs Pooled
                if pooled is not None and fe is not None:
                    F, pF = f_test_fe(df_panel, y_col, x_cols, pooled)
                    st.markdown("### 1. F-test — Pooled OLS vs Fixed Effects")
                    st.markdown(f"F = **{F:.4f}**, p = **{pF:.4f}**")
                    if pF < 0.05:
                        st.markdown('<div class="success-callout">✅ Reject H₀: individual effects exist. '
                                    'FE preferred over Pooled.</div>',
                                    unsafe_allow_html=True)
                    else:
                        st.markdown('<div class="callout">ℹ️ Cannot reject H₀. '
                                    'Pooled OLS may suffice.</div>',
                                    unsafe_allow_html=True)

                # 2. BP-LM for RE
                if pooled is not None:
                    LM, pLM = breusch_pagan_lm(df_panel, y_col, x_cols, pooled)
                    st.markdown("### 2. Breusch–Pagan LM — Pooled OLS vs Random Effects")
                    st.markdown(f"LM = **{LM:.4f}**, p = **{pLM:.4f}**")
                    if pLM < 0.05:
                        st.markdown('<div class="success-callout">✅ Reject H₀ (σ_u²=0). '
                                    'RE preferred over Pooled.</div>',
                                    unsafe_allow_html=True)
                    else:
                        st.markdown('<div class="callout">ℹ️ No significant random effect — '
                                    'Pooled OLS may suffice.</div>',
                                    unsafe_allow_html=True)

                # 3. Hausman
                if fe is not None and re_ is not None:
                    h, ph, dfh = hausman_test(fe, re_)
                    st.markdown("### 3. Hausman test — FE vs RE")
                    st.markdown(f"χ²({dfh}) = **{h:.4f}**, p = **{ph:.4f}**")
                    if ph < 0.05:
                        st.markdown('<div class="success-callout">✅ FE preferred.</div>',
                                    unsafe_allow_html=True)
                    else:
                        st.markdown('<div class="callout">ℹ️ RE preferred (more efficient).</div>',
                                    unsafe_allow_html=True)

                # 4. Heteroskedasticity
                if fe is not None:
                    resid_fe = fe['resid']
                    groups = _entity_ids(df_panel)
                    hv, phv = test_heteroskedasticity(resid_fe, groups)
                    st.markdown("### 4. Heteroskedasticity (Levene test across entities)")
                    st.markdown(f"Stat = **{hv:.4f}**, p = **{phv:.4f}**")
                    if phv < 0.05:
                        st.markdown('<div class="warning-callout">⚠️ Heteroskedasticity detected — '
                                    'use cluster-robust SE.</div>',
                                    unsafe_allow_html=True)
                    else:
                        st.markdown('<div class="success-callout">✅ No evidence of heteroskedasticity.</div>',
                                    unsafe_allow_html=True)

                    # 5. Serial correlation
                    tv, ptv = test_serial_correlation(resid_fe, groups)
                    st.markdown("### 5. Serial correlation (AR(1) test)")
                    st.markdown(f"t = **{tv:.4f}**, p = **{ptv:.4f}**")
                    if ptv < 0.05:
                        st.markdown('<div class="warning-callout">⚠️ Serial correlation detected — '
                                    'cluster SE recommended.</div>',
                                    unsafe_allow_html=True)
                    else:
                        st.markdown('<div class="success-callout">✅ No evidence of AR(1) errors.</div>',
                                    unsafe_allow_html=True)

                # 6. Residual plot
                if fe is not None:
                    st.markdown("### Residual diagnostics (FE)")
                    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
                    axes[0].scatter(fe['fitted'], fe['resid'],
                                    alpha=0.4, color='#10b981')
                    axes[0].axhline(0, color='red', linestyle='--')
                    axes[0].set_xlabel("Fitted (within)")
                    axes[0].set_ylabel("Residual (within)")
                    axes[0].set_title("Residual vs Fitted")
                    axes[0].grid(alpha=0.3)
                    sns.histplot(fe['resid'], kde=True, ax=axes[1],
                                 color='#10b981')
                    axes[1].set_title("Residual distribution")
                    axes[1].grid(alpha=0.3)
                    plt.tight_layout()
                    st.pyplot(fig); plt.close()

    # ---------------- PREDICTION TAB ----------------
    with tabs[4]:
        st.markdown("## 🔮 Prediction & Forecasting")
        if '_panel_models' not in st.session_state:
            st.info("First run **Estimate model** in the Estimation tab.")
        else:
            models = st.session_state['_panel_models']
            pooled, fe, re_ = models['pooled'], models['fe'], models['re']
            df_panel = models['df_panel']

            choice = st.radio(
                "Prediction source",
                ["In-sample fitted values",
                 "Manual prediction (enter X values)",
                 "Forecast new periods for one entity (from data)"],
                horizontal=False)

            # Choose which model to use
            if estimator == "Pooled OLS":
                active = pooled; active_name = "Pooled OLS"; mtype = 'pooled'
            elif estimator == "Fixed Effects":
                active = fe; active_name = "Fixed Effects"; mtype = 'fe'
            elif estimator == "Random Effects":
                active = re_; active_name = "Random Effects"; mtype = 're'
            else:  # Hausman
                # default to FE — user can toggle
                active = fe; active_name = "Fixed Effects"; mtype = 'fe'
                st.caption("Model used for prediction: Fixed Effects "
                           "(switch estimator in the sidebar to use a "
                           "different model).")

            if active is None:
                st.error("The chosen model was not estimated successfully.")
            else:
                # -------------- In-sample --------------
                if choice == "In-sample fitted values":
                    st.markdown(f"### Fitted values from **{active_name}**")
                    pred = active['fitted']
                    actual = active['y']
                    if mtype == 'fe':
                        # add within/overall R² comparison
                        r2 = 1 - ((actual - pred - active['alphas'][
                            df_panel.index.get_level_values(0)[0]]
                            if False else 0) ** 2).mean() / actual.var()
                        st.caption("FE fitted values are within-transformed.")
                    fig, ax = plt.subplots(figsize=(6, 4))
                    ax.scatter(actual, pred, alpha=0.4, color='#10b981')
                    lim = [min(actual.min(), pred.min()),
                           max(actual.max(), pred.max())]
                    ax.plot(lim, lim, 'r--', label='45°')
                    ax.set_xlabel("Actual"); ax.set_ylabel("Fitted")
                    ax.set_title(f"{active_name}: Actual vs Fitted")
                    ax.legend(); ax.grid(alpha=0.3)
                    st.pyplot(fig); plt.close()
                    rmse = np.sqrt(np.mean((actual - pred) ** 2))
                    st.metric("In-sample RMSE", f"{rmse:.4f}")

                # -------------- Manual --------------
                elif choice == "Manual prediction (enter X values)":
                    st.markdown("### Enter covariate values")
                    inputs = {}
                    cols = st.columns(min(len(x_cols), 4))
                    for k, xc in enumerate(x_cols):
                        with cols[k % len(cols)]:
                            inputs[xc] = st.number_input(
                                f"{xc}", value=float(df[xc].mean()),
                                key=f"pred_{xc}")
                    Xn = np.array([inputs[c] for c in x_cols])
                    if mtype == 'fe':
                        # Ask for entity (for alpha_i) or use 0
                        st.markdown("**Entity effect handling:**")
                        ent_choice = st.radio(
                            "How to handle α_i (FE)?",
                            ["Use mean of estimated α_i (≈ 0)",
                             "Use α_i = 0 (RE-style)",
                             "Use a specific entity's α_i"],
                            horizontal=False)
                        if ent_choice.startswith("Use a specific"):
                            ent_list = sorted(fe['alphas'].keys())
                            chosen_ent = st.selectbox(
                                "Choose entity", ent_list)
                            a_i = fe['alphas'][chosen_ent]
                        elif ent_choice.startswith("Use mean"):
                            a_i = np.mean(list(fe['alphas'].values()))
                        else:
                            a_i = 0.0
                        yhat = a_i + Xn @ fe['beta'][1:]
                    else:
                        beta = active['beta']
                        yhat = beta[0] + Xn @ beta[1:]
                    st.markdown(f"### Predicted {y_col} = **{yhat:.4f}**")

                # -------------- Forecast new periods --------------
                else:
                    st.markdown("### Forecast future periods for one entity")
                    ent_list = sorted(df_panel.index.get_level_values(0).unique())
                    ent = st.selectbox("Entity", ent_list)
                    n_future = st.slider("Periods to forecast", 1, 10, 3)
                    sub = df_panel.xs(ent, level=0).copy()

                    st.markdown("#### Provide future X values")
                    future_X = np.zeros((n_future, len(x_cols)))
                    cols = st.columns(min(len(x_cols), 3))
                    for k, xc in enumerate(x_cols):
                        with cols[k % len(cols)]:
                            st.markdown(f"**{xc}**")
                            for h in range(n_future):
                                future_X[h, k] = st.number_input(
                                    f"{xc} @ t+{h+1}",
                                    value=float(sub[xc].mean()),
                                    key=f"fc_{xc}_{h}")

                    if mtype == 'fe':
                        a_i = fe['alphas'].get(ent, 0.0)
                        preds = a_i + future_X @ fe['beta'][1:]
                    else:
                        beta = active['beta']
                        preds = beta[0] + future_X @ beta[1:]

                    last_t = sub.index.max()
                    future_t = [last_t + h + 1 for h in range(n_future)]
                    fc_df = pd.DataFrame({
                        'time': future_t,
                        'forecast': preds
                    })
                    st.markdown(f"### Forecast for entity {ent} ({active_name})")
                    st.dataframe(fc_df.round(4), use_container_width=True)

                    fig, ax = plt.subplots(figsize=(9, 4))
                    ax.plot(sub.index, sub[y_col], marker='o',
                            label='Historical', color='#10b981')
                    ax.plot(future_t, preds, marker='s', linestyle='--',
                            color='#dc2626', label='Forecast')
                    ax.set_xlabel(time_col); ax.set_ylabel(y_col)
                    ax.set_title(f"{ent}: {y_col} history + forecast")
                    ax.legend(); ax.grid(alpha=0.3)
                    st.pyplot(fig); plt.close()

                    st.download_button(
                        "⬇️ Download forecast CSV",
                        fc_df.to_csv(index=False).encode('utf-8'),
                        file_name=f"forecast_{ent}.csv", mime="text/csv")


def show_model(model, title, df_panel, x_cols, robust=False, model_type='pooled'):
    """Render a standard coefficient table + fit block."""
    if model is None:
        st.error(f"{title} estimation failed.")
        return
    st.markdown(f"### {title}")

    beta = model['beta']
    se = model['se'].copy()
    if robust and model_type in ('pooled', 'fe'):
        try:
            se_rob = robust_cluster_se(df_panel, model, None, x_cols,
                                       model_type)
            if se_rob is not None and len(se_rob) == len(se):
                se = se_rob
                st.caption("Standard errors are cluster-robust (by entity).")
        except Exception as e:
            st.warning(f"Robust SE failed: {e}")
    t = beta / se
    # df for pval
    dfr = model.get('df_resid', model['n'] - model['k'])
    p = 2 * (1 - stats.t.cdf(np.abs(t), df=dfr))

    tbl = pd.DataFrame({
        'Coefficient': beta,
        'Std. Error': se,
        't-stat': t,
        'p-value': p
    }, index=model['names']).round(4)
    # Drop NaN row for FE intercept
    tbl_show = tbl.copy()
    if model_type == 'fe':
        tbl_show = tbl_show.iloc[1:]
    st.dataframe(tbl_show, use_container_width=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("N obs", model['n'])
    c2.metric("R² " + ("(within)" if model_type == 'fe' else ""),
              f"{model['r2']:.4f}")
    if model_type == 'fe':
        c3.metric("Entities", model['n_groups'])
    elif model_type == 're':
        c3.metric("θ", f"{model['theta']:.3f}")
    else:
        c3.metric("k", model['k'])

    st.markdown("**Interpretation reminder:** "
                + ("*Within-entity* effect — how y changes when x changes "
                   "for the same entity over time."
                   if model_type == 'fe'
                   else ("*Weighted* within + between effect."
                         if model_type == 're'
                         else "*Conflated* within + between effect — "
                              "usually biased when u_i correlates with X.")))


if __name__ == "__main__":
    main()