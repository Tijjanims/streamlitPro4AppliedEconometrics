import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.api import acorr_ljungbox

# ----------------------------------------------------------------------
# Page config + aesthetic background
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="Testing Violations of OLS Regression Assumptions",
    page_icon="📊",
    layout="wide",
)

CUSTOM_CSS = """
<style>
.stApp {
    background: linear-gradient(135deg, #eef2f7 0%, #dbe4f0 40%, #c9d6ea 100%);
    background-attachment: fixed;
}
.block-container {
    background-color: rgba(255,255,255,0.88);
    padding: 2rem 2.5rem;
    border-radius: 18px;
    box-shadow: 0 8px 28px rgba(30,45,80,0.12);
    margin-top: 1.2rem;
    margin-bottom: 1.2rem;
}
h1, h2, h3 { color: #1f3a5f; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] {
    background-color: #e7edf6;
    border-radius: 10px 10px 0 0;
    padding: 8px 18px;
    color: #1f3a5f;
    font-weight: 600;
}
.stTabs [aria-selected="true"] {
    background-color: #1f3a5f !important;
    color: white !important;
}
div[data-testid="stMetricValue"] { color: #1f3a5f; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ----------------------------------------------------------------------
# Helper: simulated datasets with known violations
# ----------------------------------------------------------------------
def simulate_data(kind: str, n: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    x3 = rng.normal(0, 1, n)

    if kind == "Clean (no violations)":
        y = 2 + 1.5 * x1 - 0.8 * x2 + 0.5 * x3 + rng.normal(0, 1, n)
        return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})

    if kind == "Multicollinearity":
        # x2 strongly correlated with x1
        x2 = 0.95 * x1 + rng.normal(0, 0.15, n)
        y = 2 + 1.5 * x1 + 1.0 * x2 + 0.5 * x3 + rng.normal(0, 1, n)
        return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})

    if kind == "Non-normal errors":
        err = rng.exponential(scale=1.0, size=n) - 1.0  # skewed
        y = 2 + 1.5 * x1 - 0.8 * x2 + 0.5 * x3 + err
        return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})

    if kind == "Non-linearity":
        y = 2 + 1.5 * x1 + 1.2 * (x1 ** 2) - 0.8 * x2 + rng.normal(0, 1, n)
        return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})

    if kind == "Heteroscedasticity":
        err = rng.normal(0, 1, n) * (1 + np.abs(x1))  # variance grows with x1
        y = 2 + 1.5 * x1 - 0.8 * x2 + 0.5 * x3 + err
        return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})

    if kind == "Autocorrelation":
        err = np.zeros(n)
        for t in range(1, n):
            err[t] = 0.8 * err[t - 1] + rng.normal(0, 1)
        y = 2 + 1.5 * x1 - 0.8 * x2 + 0.5 * x3 + err
        return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3,
                             "time": np.arange(1, n + 1)})

    if kind == "Outliers":
        y = 2 + 1.5 * x1 - 0.8 * x2 + 0.5 * x3 + rng.normal(0, 1, n)
        idx = rng.choice(n, 8, replace=False)
        y[idx] += rng.choice([-1, 1], 8) * rng.uniform(12, 20, 8)
        return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})

    raise ValueError(kind)


# ----------------------------------------------------------------------
# Helper: fit OLS
# ----------------------------------------------------------------------
def fit_ols(df: pd.DataFrame, y_col: str, x_cols: list):
    X = sm.add_constant(df[x_cols], has_constant="add")
    model = sm.OLS(df[y_col], X).fit()
    return model


# ----------------------------------------------------------------------
# Helper: plot styling
# ----------------------------------------------------------------------
def new_fig(w=6, h=4):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    return fig, ax


# ----------------------------------------------------------------------
# Sidebar: data selection
# ----------------------------------------------------------------------
st.sidebar.header("1. Data source")
source = st.sidebar.radio(
    "Choose data",
    ["Simulated dataset", "Upload CSV", "Built-in (statsmodels)"],
)

df = None
if source == "Simulated dataset":
    kind = st.sidebar.selectbox(
        "Simulated scenario",
        [
            "Clean (no violations)",
            "Multicollinearity",
            "Non-normal errors",
            "Non-linearity",
            "Heteroscedasticity",
            "Autocorrelation",
            "Outliers",
        ],
    )
    n_sim = st.sidebar.slider("Sample size", 50, 500, 200, step=50)
    seed = st.sidebar.number_input("Random seed", 0, 9999, 42)
    df = simulate_data(kind, n=n_sim, seed=int(seed))
    st.sidebar.success(f"Loaded: {kind}")

elif source == "Upload CSV":
    file = st.sidebar.file_uploader("Upload a CSV file", type=["csv"])
    if file is not None:
        df = pd.read_csv(file)
        st.sidebar.success(f"Loaded {df.shape[0]} rows × {df.shape[1]} cols")

else:
    import statsmodels.api as sm_api
    datasets = {
        "mtcars": sm_api.datasets.get_rdataset("mtcars", "datasets").data,
        "iris": sm_api.datasets.get_rdataset("iris", "datasets").data,
        "Boston (housing)": sm_api.datasets.get_rdataset(
            "Boston", "MASS").data,
    }
    pick = st.sidebar.selectbox("Built-in dataset", list(datasets.keys()))
    df = datasets[pick].copy()
    df = df.select_dtypes(include=[np.number])
    st.sidebar.success(f"Loaded: {pick}")

# ----------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------
st.title("📊 Testing Violations of OLS Regression Assumptions")
st.caption(
    "An interactive teaching tool for checking independence (no multicollinearity), "
    "normality, linearity, constant variance, no autocorrelation, and absence of outliers."
)

if df is None:
    st.info("👈 Select a data source in the sidebar to begin.")
    st.stop()

# ----------------------------------------------------------------------
# Variable selection
# ----------------------------------------------------------------------
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if len(num_cols) < 2:
    st.error("Need at least one numeric response and one numeric predictor.")
    st.stop()

st.subheader("2. Model specification")
col1, col2 = st.columns([1, 2])
with col1:
    y_col = st.selectbox("Response variable (y)", num_cols, index=0)
with col2:
    default_x = [c for c in num_cols if c != y_col][:3]
    x_cols = st.multiselect(
        "Predictor variables (X)", [c for c in num_cols if c != y_col],
        default=default_x,
    )

if not x_cols:
    st.warning("Select at least one predictor.")
    st.stop()

model = fit_ols(df, y_col, x_cols)
resid = model.resid
fitted = model.fittedvalues

# ----------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------
tab_overview, tab_assumptions, tab_plots, tab_tutorial = st.tabs(
    ["📋 Model overview", "✅ Assumption tests", "📈 Diagnostic plots", "🎓 Tutorial & remedies"]
)

# =========================== OVERVIEW =================================
with tab_overview:
    st.subheader("OLS summary")
    st.text(model.summary().as_text())

    st.subheader("Data preview")
    st.dataframe(df.head(20), use_container_width=True)

# =========================== ASSUMPTIONS ==============================
with tab_assumptions:
    st.markdown(
        "Each test below returns a statistic and a p-value. "
        "**Rule of thumb:** p > 0.05 → no significant evidence of a violation."
    )

    # --- Multicollinearity ---
    st.markdown("### 1. Independence — absence of multicollinearity")
    if len(x_cols) < 2:
        st.info("VIF requires at least two predictors.")
    else:
        X = sm.add_constant(df[x_cols], has_constant="add")
        vif = pd.DataFrame({
            "Variable": X.columns,
            "VIF": [variance_inflation_factor(X.values, i)
                    for i in range(X.shape[1])],
        })
        vif = vif[vif["Variable"] != "const"].reset_index(drop=True)
        vif["Status"] = np.where(vif["VIF"] > 10, "🔴 severe",
                        np.where(vif["VIF"] > 5, "🟠 moderate", "🟢 ok"))
        st.dataframe(vif.style.format({"VIF": "{:.2f}"}), use_container_width=True)
        st.caption("VIF > 5 = concern, > 10 = severe multicollinearity.")

    st.divider()

    # --- Normality ---
    st.markdown("### 2. Normality — normally distributed residuals")
    sh_W, sh_p = stats.shapiro(resid)
    jb = stats.jarque_bera(resid)
    c1, c2 = st.columns(2)
    c1.metric("Shapiro-Wilk p", f"{sh_p:.4f}",
              "normal" if sh_p > 0.05 else "non-normal")
    c2.metric("Jarque-Bera p", f"{jb.pvalue:.4f}",
              "normal" if jb.pvalue > 0.05 else "non-normal")
    st.caption("p > 0.05 → fail to reject normality of residuals.")

    st.divider()

    # --- Linearity ---
    st.markdown("### 3. Linearity — model is linear in parameters")
    st.markdown(
        "Check the **residuals vs fitted** plot in the Diagnostic plots tab. "
        "A random cloud around zero suggests linearity. "
        "Below is a quick correlation test between residuals and fitted values."
    )
    r_lf, p_lf = stats.pearsonr(fitted, resid)
    st.metric("corr(fitted, residuals)", f"{r_lf:.3f}",
              "possible non-linearity" if p_lf < 0.05 and abs(r_lf) > 0.1
              else "consistent with linearity")

    st.divider()

    # --- Homoscedasticity ---
    st.markdown("### 4. Constant variance — absence of heteroscedasticity")
    bp = het_breuschpagan(resid, model.model.exog)
    c1, c2 = st.columns(2)
    c1.metric("Breusch-Pagan LM", f"{bp[0]:.3f}")
    c2.metric("Breusch-Pagan p", f"{bp[1]:.4f}",
              "homoscedastic" if bp[1] > 0.05 else "heteroscedastic")
    st.caption("p > 0.05 → no significant evidence of heteroscedasticity.")

    st.divider()

    # --- Autocorrelation ---
    st.markdown("### 5. Autocorrelation — absence of serial correlation")
    dw = durbin_watson(resid)
    lb = acorr_ljungbox(resid, lags=[10], return_df=True)
    c1, c2 = st.columns(2)
    c1.metric("Durbin-Watson", f"{dw:.3f}",
              "≈2 → no autocorr" if 1.5 < dw < 2.5 else "possible autocorr")
    c2.metric("Ljung-Box p (lag 10)", f"{lb['lb_pvalue'].iloc[0]:.4f}",
              "no autocorr" if lb['lb_pvalue'].iloc[0] > 0.05 else "autocorr")

    st.divider()

    # --- Outliers ---
    st.markdown("### 6. Outliers — absence of influential outliers")
    infl = model.get_influence()
    cooks = infl.cooks_distance[0]
    student_r = infl.resid_studentized_external
    n_obs, k = model.nobs, len(x_cols)
    threshold = 4 / n_obs
    st.metric("Cook's D > 4/n (count)", f"{int((cooks > threshold).sum())}",
              "check plot" if (cooks > threshold).sum() > 0 else "no major outliers")
    st.metric("|Studentized residuals| > 3 (count)",
              f"{int((np.abs(student_r) > 3).sum())}")

# =========================== PLOTS ====================================
with tab_plots:
    st.subheader("Residuals vs Fitted — check linearity & constant variance")
    fig, ax = new_fig(8, 4.5)
    ax.scatter(fitted, resid, alpha=0.6, edgecolor="k", s=30)
    ax.axhline(0, color="crimson", linestyle="--", lw=1)
    ax.set_xlabel("Fitted values")
    ax.set_ylabel("Residuals")
    st.pyplot(fig)

    st.subheader("Q-Q plot — check normality")
    fig, ax = new_fig(6, 4.5)
    sm.qqplot(resid, line="45", fit=True, ax=ax)
    st.pyplot(fig)

    st.subheader("Scale-Location — check constant variance")
    fig, ax = new_fig(8, 4.5)
    ax.scatter(fitted, np.sqrt(np.abs(student_r)), alpha=0.6, edgecolor="k", s=30)
    ax.set_xlabel("Fitted values")
    ax.set_ylabel("√|Studentized residuals|")
    st.pyplot(fig)

    st.subheader("Cook's Distance — check influential outliers")
    fig, ax = new_fig(8, 4)
    ax.stem(np.arange(len(cooks)), cooks, basefmt=" ")
    ax.axhline(threshold, color="crimson", linestyle="--", lw=1,
               label=f"4/n = {threshold:.4f}")
    ax.set_xlabel("Observation index")
    ax.set_ylabel("Cook's D")
    ax.legend()
    st.pyplot(fig)

    st.subheader("Correlation heatmap — check multicollinearity")
    fig, ax = new_fig(6, 4.5)
    sns.heatmap(df[x_cols].corr(), annot=True, fmt=".2f",
                cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    st.pyplot(fig)

# =========================== TUTORIAL =================================
with tab_tutorial:
    st.markdown("""
## 🎓 Tutorial — How to use this app

### Step 1 — Choose your data
Use the sidebar on the left to pick one of three sources:

| Source | What you get |
|--------|--------------|
| **Simulated dataset** | A scenario with a *known* violation baked in. Perfect for learning to recognise the symptom. Choose from *Clean*, *Multicollinearity*, *Non-normal errors*, *Non-linearity*, *Heteroscedasticity*, *Autocorrelation*, or *Outliers*. |
| **Upload CSV** | Your own data — every column must be numeric or convertible. |
| **Built-in** | `mtcars`, `iris`, `Boston` for real-world practice. |

### Step 2 — Specify the model
Pick the **response variable (y)** and the **predictors (X)**. The app fits an OLS model
`y = β0 + β1·x1 + … + βk·xk + ε` using `statsmodels`.

### Step 3 — Read the results
Open the **✅ Assumption tests** tab. Each assumption has its own test:

| Assumption | Test used | Good result |
|------------|-----------|-------------|
| Independence (no multicollinearity) | Variance Inflation Factor (VIF) | VIF < 5 |
| Normality | Shapiro-Wilk + Jarque-Bera | p > 0.05 |
| Linearity | corr(fitted, residuals) + plot | weak correlation, random plot |
| Constant variance | Breusch-Pagan | p > 0.05 |
| No autocorrelation | Durbin-Watson + Ljung-Box | DW ≈ 2, LB p > 0.05 |
| No influential outliers | Cook's D, Studentized residuals | Cook's D < 4/n, |r| < 3 |

### Step 4 — Inspect the diagnostic plots
The **📈 Diagnostic plots** tab shows the classic four residual plots plus a
correlation heatmap. Learn to *see* a violation:
- **Curved residuals vs fitted** → non-linearity
- **Fan-shaped residuals** → heteroscedasticity
- **S-shaped Q-Q plot** → non-normal errors
- **One spike in Cook's D** → influential outlier
- **Dark red heatmap cells** → multicollinearity

### Step 5 — Read the remedial measures
See the table below.

---

## 🛠 Remedial measures

| Violation | Immediate fix | Longer-term fix |
|-----------|---------------|-----------------|
| **Multicollinearity** (VIF > 10) | Drop one of the correlated predictors | PCA / Ridge / Lasso; collect more data |
| **Non-normal residuals** | Transform the *response* (log, sqrt, Box-Cox) | Robust standard errors; GLM (Gamma, Inverse Gaussian) |
| **Non-linearity** | Add polynomial terms (x², x³) or log terms | Spline regression, GAM |
| **Heteroscedasticity** | Transform response (log); weighted least squares | Heteroscedasticity-robust standard errors (White, HC3) |
| **Autocorrelation** | Add lagged terms; Newey-West standard errors | ARIMA / dynamic regression |
| **Influential outliers** | Verify data entry; refit without them and compare | Robust regression (`statsmodels.RLM`) |

### Interpreting the effect of a fix
After applying a remedy, refit the model and re-check the same tab. The goal is
**not** "all p-values > 0.05 forever" — the goal is that **no serious violation
remains**. Small deviations are normal in real data; use judgement.
""")