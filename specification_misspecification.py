"""
Regression Specification & Misspecification Explorer
-----------------------------------------------------
An interactive teaching tool for econometrics students.

Covers:
  • Inclusion of irrelevant variables
  • Omission of relevant variables
  • Functional form misspecification
  • Diagnostics: Ramsey RESET, Jarque–Bera, Shapiro–Wilk, visual inspection
"""

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import statsmodels.api as sm
from statsmodels.stats.diagnostic import linear_reset
from statsmodels.stats.stattools import jarque_bera
from scipy import stats

# ---------------------------------------------------------------------------
# Page configuration & theme
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Specification & Misspecification Lab",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    /* Global */
    .main {background: linear-gradient(180deg,#f7f9fc 0%, #eef2f9 100%);}
    h1, h2, h3 {color:#1f2a44; font-family:'Segoe UI', sans-serif;}
    .block-container {padding-top: 1.5rem;}

    /* Metric cards */
    div[data-testid="stMetric"] {
        background: white;
        border-radius: 14px;
        padding: 18px 18px 12px 18px;
        box-shadow: 0 4px 14px rgba(31,42,68,0.08);
        border-left: 5px solid #4c6ef5;
    }
    div[data-testid="stMetricLabel"] {font-weight:600; color:#4c6ef5;}
    div[data-testid="stMetricValue"] {font-size:1.35rem; color:#1f2a44;}

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg,#1f2a44 0%, #2b3a67 100%);
    }
    section[data-testid="stSidebar"] * {color:#e9eefc !important;}
    section[data-testid="stSidebar"] .stSelectbox label,
    section[data-testid="stSidebar"] .stSlider label {color:#c9d4f5 !important;}

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {gap: 8px;}
    .stTabs [data-baseweb="tab"] {
        background:#e6ecfa; border-radius:10px 10px 0 0;
        padding:8px 18px; font-weight:600; color:#1f2a44;
    }
    .stTabs [aria-selected="true"] {
        background:#4c6ef5 !important; color:white !important;
    }

    /* Info/status boxes */
    .status-good {background:#e6f7ee;border-left:6px solid #2f9e44;
        padding:12px 16px;border-radius:8px;margin:8px 0;color:#1b4332;}
    .status-bad  {background:#fdecec;border-left:6px solid #e03131;
        padding:12px 16px;border-radius:8px;margin:8px 0;color:#7a1313;}
    .status-warn {background:#fff4e6;border-left:6px solid #f08c00;
        padding:12px 16px;border-radius:8px;margin:8px 0;color:#7a4b00;}

    /* Buttons */
    .stButton>button {
        background: linear-gradient(90deg,#4c6ef5,#6c8cff);
        color:white;border:none;border-radius:10px;
        padding:0.5rem 1.4rem;font-weight:600;
        box-shadow:0 4px 12px rgba(76,110,245,.35);
    }
    .stButton>button:hover {transform:translateY(-1px);}

    /* Tutorial-specific styles */
    .tut-step {
        background:white; border-radius:12px; padding:18px 22px; margin:10px 0;
        box-shadow:0 4px 14px rgba(31,42,68,0.08);
        border-left:6px solid #4c6ef5;
    }
    .tut-step h4 {margin-top:0; color:#1f2a44;}
    .tut-badge {
        display:inline-block; background:#4c6ef5; color:white;
        border-radius:20px; padding:2px 12px; font-size:0.8rem;
        font-weight:700; margin-right:8px;
    }
    .tut-callout {
        background:#eef2f9; border-radius:10px; padding:14px 18px; margin:10px 0;
        border-left:6px solid #6c8cff; color:#1f2a44;
    }
    .tut-formula {
        background:#1f2a44; color:#e9eefc; border-radius:10px;
        padding:14px 18px; margin:10px 0; font-family:'Consolas', monospace;
        font-size:0.95rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data-generating processes
# ---------------------------------------------------------------------------
def dgp_true(n, seed):
    """Correctly specified model: y = 2 + 3*x1 - 1.5*x2 + e"""
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0, 1.5, n)
    x2 = rng.normal(0, 1.0, n)
    e = rng.normal(0, 1.0, n)
    y = 2 + 3.0 * x1 - 1.5 * x2 + e
    z1 = rng.normal(0, 1.5, n)
    z2 = rng.normal(0, 1.0, n)
    w = 0.85 * x1 + rng.normal(0, 0.6, n)
    return pd.DataFrame(dict(y=y, x1=x1, x2=x2, z1=z1, z2=z2, w=w))


def dgp_quadratic(n, seed):
    """True model: y = 1 + 2*x1 + 0.9*x1^2 - 1*x2 + e  (functional form issue)"""
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(-3, 3, n)
    x2 = rng.normal(0, 1.0, n)
    e = rng.normal(0, 1.2, n)
    y = 1 + 2 * x1 + 0.9 * x1**2 - 1 * x2 + e
    z1 = rng.normal(0, 1.5, n)
    z2 = rng.normal(0, 1.0, n)
    w = 0.85 * x1 + rng.normal(0, 0.6, n)
    return pd.DataFrame(dict(y=y, x1=x1, x2=x2, z1=z1, z2=z2, w=w))


def dgp_interaction(n, seed):
    """True model with interaction: y = 2 + 2*x1 + 1.5*x2 + 1.2*x1*x2 + e"""
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    e = rng.normal(0, 1.0, n)
    y = 2 + 2 * x1 + 1.5 * x2 + 1.2 * x1 * x2 + e
    z1 = rng.normal(0, 1.5, n)
    z2 = rng.normal(0, 1.0, n)
    w = 0.85 * x1 + rng.normal(0, 0.6, n)
    return pd.DataFrame(dict(y=y, x1=x1, x2=x2, z1=z1, z2=z2, w=w))


DGP_MAP = {
    "Linear (correct)": dgp_true,
    "Quadratic (functional form issue)": dgp_quadratic,
    "Interaction (functional form issue)": dgp_interaction,
}


# ---------------------------------------------------------------------------
# Diagnostic helpers
# ---------------------------------------------------------------------------
def fit_ols(X, y):
    Xc = sm.add_constant(X)
    return sm.OLS(y, Xc).fit()


def reset_pvalue(model, power=3):
    """Ramsey RESET p-value; fall back if statsmodels errors."""
    try:
        res = linear_reset(model, power=power, use_f=True)
        return float(res.pvalue), "F"
    except Exception:
        y = model.model.endog
        X = model.model.exog
        fitted = model.fittedvalues
        Xr = np.column_stack([X, *[fitted**i for i in range(2, power + 1)]])
        r = sm.OLS(y, Xr).fit()
        R = np.zeros((power - 1, Xr.shape[1]))
        for i in range(power - 1):
            R[i, X.shape[1] + i] = 1
        f = r.f_test(R)
        return float(f.pvalue), "F"


def normality_tests(residuals):
    jb_stat, jb_p, skew, kurt = jarque_bera(residuals)
    sw_stat, sw_p = stats.shapiro(residuals)
    return dict(jb_stat=jb_stat, jb_p=jb_p, skew=skew, kurt=kurt,
                sw_stat=sw_stat, sw_p=sw_p)


def vif_table(X):
    """Compute VIF for design matrix (no constant)."""
    cols = X.columns.tolist()
    vifs = {}
    for c in cols:
        others = [o for o in cols if o != c]
        r2 = sm.OLS(X[c], sm.add_constant(X[others])).fit().rsquared
        vifs[c] = np.inf if r2 >= 1 else 1.0 / (1.0 - r2)
    return pd.DataFrame({"Variable": list(vifs.keys()),
                         "VIF": list(vifs.values())})


def status_box(ok, good_msg, bad_msg):
    cls = "status-good" if ok else "status-bad"
    msg = good_msg if ok else bad_msg
    st.markdown(f'<div class="{cls}">{msg}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------
st.sidebar.title("⚙️ Simulation Controls")
st.sidebar.markdown("Configure the data-generating process and sample size.")
dgp_choice = st.sidebar.selectbox("Data-generating process (DGP)", list(DGP_MAP.keys()))
n_obs = st.sidebar.slider("Sample size (n)", 60, 800, 250, step=10)
seed = st.sidebar.number_input("Random seed", 0, 9999, 42, step=1)

st.sidebar.markdown("---")
st.sidebar.subheader("🧩 Model Specification")
all_vars = ["x1", "x2", "z1", "z2", "w"]
selected = st.sidebar.multiselect(
    "Include regressors:",
    all_vars,
    default=["x1", "x2"],
    help=(
        "x1, x2 are the *true* regressors.\n\n"
        "z1, z2 are **irrelevant** (should be excluded).\n\n"
        "w is **relevant** but collinear with x1 — omitting it creates omitted-variable bias."
    ),
)

st.sidebar.markdown("---")
st.sidebar.subheader("🔬 Additional Diagnostics")
add_poly = st.sidebar.checkbox("Include x1² (test functional form)")
add_inter = st.sidebar.checkbox("Include x1·x2 interaction")

# ---------------------------------------------------------------------------
# Generate data
# ---------------------------------------------------------------------------
df = DGP_MAP[dgp_choice](n_obs, seed)

if not selected:
    st.warning("⚠️ Select at least one regressor in the sidebar to fit a model.")
    st.stop()

# Build design matrix with optional features
X = df[selected].copy()
if add_poly:
    X["x1_sq"] = df["x1"] ** 2
if add_inter:
    X["x1_x2"] = df["x1"] * df["x2"]

y = df["y"]

model = fit_ols(X, y)
resid = model.resid
fitted = model.fittedvalues

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("📈 Regression Specification & Misspecification Lab")
st.markdown(
    "Explore how **irrelevant variables**, **omitted variables**, and "
    "**functional-form errors** affect an OLS regression — and learn to "
    "diagnose them with **Ramsey RESET**, **normality tests**, and **visual inspection**."
)

# ---------------------------------------------------------------------------
# Top metric cards
# ---------------------------------------------------------------------------
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("R²", f"{model.rsquared:.4f}")
c2.metric("Adj. R²", f"{model.rsquared_adj:.4f}")
c3.metric("F-stat p", f"{model.f_pvalue:.3e}")
c4.metric("AIC", f"{model.aic:.1f}")
c5.metric("BIC", f"{model.bic:.1f}")

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab0, tab1, tab2, tab3, tab4 = st.tabs(
    ["📚 Tutorial", "🔎 Regression Output", "🧪 Diagnostic Tests",
     "📊 Visual Inspection", "🧠 Interpretation"]
)

# ===========================================================================
# TAB 0: TUTORIAL
# ===========================================================================
with tab0:
    st.header("📚 Welcome to the Specification & Misspecification Lab")
    st.markdown(
        """
This app is a **sandbox for diagnosing regression specification errors**.
It generates synthetic data from a known data-generating process (DGP) so you can
see, in real time, what goes wrong when you **include irrelevant variables**,
**omit relevant variables**, or **use the wrong functional form**.

The tutorial below walks you through the layout, the diagnostics, and a
recommended workflow. Read it once, then experiment!
"""
    )

    # ---- Section 1: What is specification error? ---------------------------
    st.markdown("### 1️⃣ What is a specification error?")
    st.markdown(
        """
A **specification error** occurs when the regression you estimate does not match
the true relationship in the population. Three classic cases appear in every
econometrics textbook:

| Error type | What it means | Main consequence |
|---|---|---|
| **Irrelevant variables** | You include regressors that don't belong (their true coefficient is 0) | Inflates standard errors, lowers adjusted R² and the F-stat, but coefficients stay **unbiased** |
| **Omitted relevant variables (OVB)** | You leave out a variable that belongs and is correlated with included regressors | **Biased and inconsistent** coefficients |
| **Functional-form error** | You fit a linear model when the truth is nonlinear (quadratic, interaction, log, …) | Biased predictions, curved residuals, wrong inference |
"""
    )

    # ---- Section 2: The sidebar --------------------------------------------
    st.markdown("### 2️⃣ The sidebar — your control panel")
    st.markdown(
        """
Everything is driven from the **left sidebar**:

- **Data-generating process (DGP)** — Pick the truth behind the data:
  - *Linear (correct)* — no functional-form issue.
  - *Quadratic* — the true model contains `x1²`.
  - *Interaction* — the true model contains `x1 × x2`.
- **Sample size (n)** — Larger n makes tests more powerful (small effects become significant).
- **Random seed** — Change it to see sampling variability across replications.
- **Include regressors** — The heart of the app:
  - `x1`, `x2` → the **true** regressors.
  - `z1`, `z2` → **irrelevant** variables (should be dropped).
  - `w` → **relevant** but **correlated with x1** (omitting it produces OVB).
- **Additional diagnostics** — Tick these to *fix* functional-form problems:
  - `x1²` — adds a quadratic term.
  - `x1·x2` — adds an interaction term.
"""
    )

    # ---- Section 3: The tabs -----------------------------------------------
    st.markdown("### 3️⃣ The tabs — what each panel does")
    st.markdown(
        """
- **🔎 Regression Output** — OLS coefficient table, true DGP reference, and a **VIF** table to detect multicollinearity.
- **🧪 Diagnostic Tests** — Formal tests: **Ramsey RESET**, **Jarque–Bera**, and **Shapiro–Wilk**, each with a colour-coded ✅/❌ verdict.
- **📊 Visual Inspection** — Four plots: **Residuals vs Fitted**, **Normal Q–Q**, **Histogram of residuals**, and **Actual vs Fitted**.
- **🧠 Interpretation** — Theory recap plus four guided exercises.
"""
    )

    # ---- Section 4: Diagnostic toolkit --------------------------------------
    st.markdown("### 4️⃣ The diagnostic toolkit (in plain English)")

    with st.container():
        st.markdown('<div class="tut-step">', unsafe_allow_html=True)
        st.markdown(
            '<h4><span class="tut-badge">TEST 1</span>Ramsey RESET</h4>',
            unsafe_allow_html=True,
        )
        st.markdown(
            """
**What it detects:** Functional-form misspecification (missing nonlinear terms).

**How it works:** It augments your regression with powers of the fitted values
(ŷ², ŷ³, …) and tests whether those extra terms add explanatory power.

**Hypotheses:**
- H₀: The model is correctly specified.
- H₁: The model is misspecified (nonlinear terms belong).

**Rule of thumb:** If the RESET *p-value* < 0.05 → **reject H₀** → try adding `x1²`, an interaction, or a transformation.
"""
        )
        st.markdown('</div>', unsafe_allow_html=True)

    with st.container():
        st.markdown('<div class="tut-step">', unsafe_allow_html=True)
        st.markdown(
            '<h4><span class="tut-badge">TEST 2</span>Jarque–Bera & Shapiro–Wilk (normality)</h4>',
            unsafe_allow_html=True,
        )
        st.markdown(
            """
**What they detect:** Non-normal residuals (skewness or excess kurtosis).

**Why it matters:** OLS inference (t- and F-tests) relies on normality of residuals
in small samples. Non-normal residuals can signal **outliers**, **omitted
variables**, or the **wrong functional form** — normality is not just an
academic concern, it is a *symptom*.

- **Jarque–Bera** — based on skewness + kurtosis. Good for large samples.
- **Shapiro–Wilk** — more powerful for moderate samples (n ≲ 5000).

**Rule of thumb:** *p* < 0.05 → residuals are **not normal** → look at the **Q–Q plot** and **histogram** to see how.
"""
        )
        st.markdown('</div>', unsafe_allow_html=True)

    with st.container():
        st.markdown('<div class="tut-step">', unsafe_allow_html=True)
        st.markdown(
            '<h4><span class="tut-badge">TEST 3</span>Visual inspection & VIF</h4>',
            unsafe_allow_html=True,
        )
        st.markdown(
            """
**Residuals vs Fitted** — If you see a **U-shape / smile / frown**, you have curvature → functional-form error.

**Normal Q–Q plot** — Points on the 45° line ⇒ normal. S-shaped or heavy tails ⇒ non-normal.

**Histogram** — Visual counterpart to Jarque–Bera.

**Actual vs Fitted** — Points should cluster around the 45° line; systematic deviations reveal bias.

**VIF (Variance Inflation Factor)** — Flags multicollinearity:
- VIF < 5 ✅ OK
- 5 ≤ VIF < 10 ⚠️ moderate
- VIF ≥ 10 ❌ severe
"""
        )
        st.markdown('</div>', unsafe_allow_html=True)

    # ---- Section 5: Recommended workflow -----------------------------------
    st.markdown("### 5️⃣ Recommended diagnostic workflow")
    st.markdown(
        """
Follow this five-step loop every time you change the model:

<div class="tut-callout">
<b>Step 1 — Plot.</b> Open <i>📊 Visual Inspection</i> and look at <b>Residuals vs Fitted</b> for curvature.<br>
<b>Step 2 — Test.</b> Open <i>🧪 Diagnostic Tests</i> and read the <b>Ramsey RESET</b> p-value.<br>
<b>Step 3 — Check multicollinearity.</b> Look at the <b>VIF</b> table in <i>🔎 Regression Output</i>.<br>
<b>Step 4 — Compare fit.</b> Record <b>Adj. R² / AIC / BIC</b> across specifications.<br>
<b>Step 5 — Iterate.</b> Add or drop regressors, tick <b>x1²</b> or <b>x1·x2</b>, then repeat.
</div>

**Success criteria** for these DGPs: RESET p > 0.05, JB p > 0.05, SW p > 0.05, all VIF < 10, and the coefficient on `x1` close to its true value.
"""
    )

    # ---- Section 6: Worked examples -----------------------------------------
    st.markdown("### 6️⃣ Three worked examples — try these now")

    st.markdown("#### 🅰️ Example A — Irrelevant variables")
    st.markdown(
        """
1. DGP = **Linear (correct)**; regressors = `x1, x2`. Note Adj. R².
2. Now add `z1, z2`. Observe: **Adj. R² falls**, **AIC/BIC rise**, standard errors inflate.
3. RESET still does **not** reject → the *functional form* is fine; the problem is **over-fitting**.
4. Remove `z1, z2` → back to a clean model.
"""
    )

    st.markdown("#### 🅱️ Example B — Omitted variable bias")
    st.markdown(
        """
1. Regressors = `x1` only. The estimated coefficient on `x1` is **biased upward** (true value = 3).
2. Add `w` (relevant, correlated with `x1`). The x1 coefficient moves **toward 3** — bias shrinks.
3. But watch the **VIF** explode! `x1` and `w` are collinear — a classic **bias–variance trade-off**.
4. Report both models side-by-side: bias vs. precision.
"""
    )

    st.markdown("#### 🅲 Example C — Functional-form error")
    st.markdown(
        """
1. DGP = **Quadratic**; regressors = `x1, x2`. RESET **rejects**; residuals vs fitted shows a **U-shape**.
2. Tick **Include x1²** in the sidebar. RESET **no longer rejects**; residuals look random.
3. Repeat with the **Interaction** DGP: instead of x1², tick **Include x1·x2 interaction**.
4. Compare AIC/BIC before and after — the correctly specified model wins.
"""
    )

    # ---- Section 7: Formulas -----------------------------------------------
    st.markdown("### 7️⃣ The formulas behind the tests (for reference)")
    st.markdown(
        """
<div class="tut-formula">
<b>Ramsey RESET:</b>  y = Xβ + γ₂ŷ² + γ₃ŷ³ + ε  →  H₀: γ₂ = γ₃ = 0  (F-test)<br><br>
<b>Jarque–Bera:</b>  JB = n/6 · [ S² + (K−3)²/4 ]  ~ χ²(2) under H₀<br><br>
<b>Shapiro–Wilk:</b>  W = (Σ aᵢ x₍ᵢ₎)² / Σ (xᵢ − x̄)²  (small p ⇒ reject normality)<br><br>
<b>VIFⱼ:</b>  1 / (1 − Rⱼ²)  where Rⱼ² is from regressing xⱼ on the other regressors<br><br>
<b>Omitted-variable bias:</b>  E[β̂₁] = β₁ + β₂ · δ  where δ = coefficient of x₁ in a regression of the omitted var on x₁
</div>
"""
    )

    # ---- Section 8: FAQ -----------------------------------------------------
    st.markdown("### 8️⃣ FAQ")
    with st.expander("Why do I sometimes get different verdicts from JB and SW?"):
        st.markdown(
            "They weight skewness and kurtosis differently, and SW is more powerful in "
            "small samples. When they disagree, trust the **Q–Q plot** and the **histogram** "
            "to decide what's actually wrong."
        )
    with st.expander("Why is my x1 coefficient still biased even after adding x1²?"):
        st.markdown(
            "Because there are **two** things going on. x1² fixes the *functional form*, "
            "but if `w` is omitted you still have **OVB**. Fix one issue at a time and "
            "re-check the diagnostics."
        )
    with st.expander("What if RESET doesn't reject but residuals still look weird?"):
        st.markdown(
            "RESET is a *joint* test and can have low power in small samples, or the misspecification "
            "may be subtle. Increase **n** (sidebar) and re-run. Always combine formal tests with "
            "**visual inspection**."
        )
    with st.expander("Why does VIF blow up when I add w?"):
        st.markdown(
            "Because in the DGP, `w = 0.85 · x1 + noise`. They are highly correlated by construction. "
            "This mirrors real data: important controls are often correlated with the variable of "
            "interest. You must trade off **bias** (omitting w) against **variance** (including w)."
        )

    st.markdown("---")
    st.success("✅ You're ready! Open the other tabs and start experimenting.")

# ===========================================================================
# TAB 1: REGRESSION OUTPUT
# ===========================================================================
with tab1:
    left, right = st.columns([3, 2])

    with left:
        st.subheader("OLS Estimates")
        coef_df = pd.DataFrame({
            "Coefficient": model.params,
            "Std. Error": model.bse,
            "t-stat": model.tvalues,
            "p-value": model.pvalues,
        }).round(4)
        st.dataframe(coef_df, use_container_width=True, height=min(420, 60 + 35 * len(coef_df)))

        st.markdown("#### True DGP (for reference)")
        truth = {
            "Linear (correct)": "y = 2 + 3·x1 − 1.5·x2 + ε",
            "Quadratic (functional form issue)": "y = 1 + 2·x1 + 0.9·x1² − 1·x2 + ε",
            "Interaction (functional form issue)": "y = 2 + 2·x1 + 1.5·x2 + 1.2·x1·x2 + ε",
        }[dgp_choice]
        st.info(f"**{dgp_choice}**  →  {truth}")

    with right:
        st.subheader("Multicollinearity (VIF)")
        vif_df = vif_table(X)
        vif_df["Flag"] = np.where(vif_df["VIF"] > 10, "⚠️ high",
                            np.where(vif_df["VIF"] > 5, "⚠️ moderate", "✅ ok"))
        st.dataframe(vif_df.round(2), use_container_width=True)
        st.caption("VIF > 10 signals severe multicollinearity — typical when the relevant variable **w** is combined with **x1**.")

# ===========================================================================
# TAB 2: DIAGNOSTIC TESTS
# ===========================================================================
with tab2:
    st.subheader("Ramsey RESET (functional-form misspecification)")
    reset_p, reset_kind = reset_pvalue(model, power=3)
    status_box(
        reset_p > 0.05,
        f"✅ RESET p-value = {reset_p:.4f} → fail to reject H₀ (no evidence of functional-form misspecification).",
        f"❌ RESET p-value = {reset_p:.4f} → reject H₀. Evidence of **functional-form misspecification** (try adding x1², interaction, or a nonlinear term).",
    )

    st.subheader("Normality of Residuals")
    nt = normality_tests(resid)
    col_a, col_b = st.columns(2)
    with col_a:
        status_box(
            nt["jb_p"] > 0.05,
            f"✅ Jarque–Bera p = {nt['jb_p']:.4f} → residuals consistent with normality.",
            f"❌ Jarque–Bera p = {nt['jb_p']:.4f} → residuals are **not normal** (skew = {nt['skew']:.2f}, kurt = {nt['kurt']:.2f}).",
        )
        st.caption(f"JB statistic = {nt['jb_stat']:.3f}")
    with col_b:
        status_box(
            nt["sw_p"] > 0.05,
            f"✅ Shapiro–Wilk p = {nt['sw_p']:.4f} → residuals consistent with normality.",
            f"❌ Shapiro–Wilk p = {nt['sw_p']:.4f} → residuals **depart from normality**.",
        )
        st.caption(f"SW statistic = {nt['sw_stat']:.3f}")

    st.markdown("---")
    st.subheader("Summary table of diagnostics")
    summary = pd.DataFrame({
        "Test": ["Ramsey RESET (p)", "Jarque–Bera (p)", "Shapiro–Wilk (p)"],
        "Statistic": [f"{reset_p:.4f}", f"{nt['jb_stat']:.3f}", f"{nt['sw_stat']:.3f}"],
        "p-value": [f"{reset_p:.4f}", f"{nt['jb_p']:.4f}", f"{nt['sw_p']:.4f}"],
        "Verdict": [
            "✅ OK" if reset_p > 0.05 else "❌ Misspecified",
            "✅ OK" if nt["jb_p"] > 0.05 else "❌ Non-normal",
            "✅ OK" if nt["sw_p"] > 0.05 else "❌ Non-normal",
        ],
    })
    st.dataframe(summary, use_container_width=True, hide_index=True)

# ===========================================================================
# TAB 3: VISUAL INSPECTION
# ===========================================================================
with tab3:
    st.subheader("Visual Inspection of Residuals")

    fig1 = px.scatter(
        x=fitted, y=resid, opacity=0.65,
        labels={"x": "Fitted values", "y": "Residuals"},
        title="Residuals vs Fitted (look for curvature / pattern)",
        color_discrete_sequence=["#4c6ef5"],
    )
    fig1.add_hline(y=0, line_dash="dash", line_color="#e03131")
    fig1.update_layout(template="plotly_white", height=380)

    qq = stats.probplot(resid, dist="norm")
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=qq[0][0], y=qq[0][1], mode="markers",
        marker=dict(color="#4c6ef5", size=6, opacity=0.7), name="Sample"
    ))
    fig2.add_trace(go.Scatter(
        x=qq[0][0], y=qq[1][1] + qq[1][0] * qq[0][0], mode="lines",
        line=dict(color="#e03131", dash="dash"), name="Theoretical"
    ))
    fig2.update_layout(
        title="Normal Q–Q Plot (points on line ⇒ normal residuals)",
        xaxis_title="Theoretical quantiles", yaxis_title="Sample quantiles",
        template="plotly_white", height=380,
    )

    col1, col2 = st.columns(2)
    col1.plotly_chart(fig1, use_container_width=True)
    col2.plotly_chart(fig2, use_container_width=True)

    fig3 = px.histogram(
        resid, nbins=30, marginal="box",
        color_discrete_sequence=["#6c8cff"],
        title="Histogram of Residuals",
    )
    fig3.add_vline(x=0, line_dash="dash", line_color="#e03131")
    fig3.update_layout(template="plotly_white", height=360, showlegend=False)

    fig4 = px.scatter(
        x=y, y=fitted, opacity=0.6,
        labels={"x": "Actual y", "y": "Fitted y"},
        title="Actual vs Fitted",
        color_discrete_sequence=["#2f9e44"],
    )
    lo, hi = min(y.min(), fitted.min()), max(y.max(), fitted.max())
    fig4.add_trace(go.Scatter(
        x=[lo, hi], y=[lo, hi], mode="lines",
        line=dict(color="#e03131", dash="dash"), name="45°"
    ))
    fig4.update_layout(template="plotly_white", height=360)

    c3, c4 = st.columns(2)
    c3.plotly_chart(fig3, use_container_width=True)
    c4.plotly_chart(fig4, use_container_width=True)

# ===========================================================================
# TAB 4: INTERPRETATION
# ===========================================================================
with tab4:
    st.subheader("🧠 How to interpret what you see")
    st.markdown(
"""
**1. Irrelevant variables (z1, z2 in the sidebar).**
Including them inflates standard errors, reduces adjusted R², and lowers the F-statistic — but does **not** bias coefficients. Watch how adjusted R² drops when you add them.

**2. Omitted relevant variable (w).**

Because **w** is correlated with **x1**, omitting it produces **omitted-variable bias (OVB)** in the x1 coefficient. 
Notice that including **x1** and **w** together raises VIF (they are collinear) — a textbook trade-off between bias and variance.
""")