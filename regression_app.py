import streamlit as st
import pandas as pd
import numpy as np
import statsmodels.api as sm
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import r2_score, mean_squared_error

# -------------------------------------------------------------------
# Page configuration
# -------------------------------------------------------------------
st.set_page_config(
    page_title="Regression Practice Lab",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Regression Practice Lab")
st.markdown(
    "Estimate **simple** and **multiple** linear regression models, "
    "visualise the fit, manage your data, and make predictions."
)

# -------------------------------------------------------------------
# Tutorial (in an expander so it doesn't interfere with the workflow)
# -------------------------------------------------------------------
with st.expander("📚 Tutorial — read this first!", expanded=False):
    st.header("Welcome to the Regression Practice Lab")
    st.markdown(
        """
        This app is an interactive learning environment for **linear regression**.
        Work through the sections below to understand what regression is, how to
        use this app, and how to interpret the results.
        """
    )

    st.subheader("1. What is Linear Regression?")
    st.markdown(
        r"""
        Linear regression is a statistical method used to model the **relationship**
        between one or more **independent variables** (predictors, X) and a
        **dependent variable** (outcome, Y). The simplest form is:

        $$Y = \beta_0 + \beta_1 X + \varepsilon$$

        - **$\beta_0$** is the intercept (value of Y when X = 0)
        - **$\beta_1$** is the slope (change in Y for a 1-unit change in X)
        - **$\varepsilon$** is the error term (what the model does not explain)

        For **multiple regression**, we extend this to many predictors:

        $$Y = \beta_0 + \beta_1 X_1 + \beta_2 X_2 + \dots + \beta_k X_k + \varepsilon$$
        """
    )

    st.subheader("2. Simple vs. Multiple Regression")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
            **Simple Regression**
            - One predictor variable
            - Easy to visualise as a line
            - Example: *Predict height from age*
            """
        )
    with col2:
        st.markdown(
            """
            **Multiple Regression**
            - Two or more predictors
            - Harder to visualise directly
            - Example: *Predict house price from size, bedrooms, and location*
            """
        )

    st.subheader("3. How to Use This App")
    st.markdown(
        """
        The app is organised into numbered sections:

        | Section | Purpose |
        |---|---|
        | 🗂️ **Sidebar** | Add/remove rows, add/delete variables, reset the dataset. |
        | 1️⃣ **Data** | Edit cells directly in the table. |
        | 2️⃣ **Model Specification** | Pick the outcome (Y) and predictor(s) (X). One = simple, more = multiple. |
        | 3️⃣ **Estimation Results** | Inspect coefficients, R², adjusted R², and F-statistic. |
        | 4️⃣ **Charts** | Visualise fit, residuals, and partial effects. |
        | 5️⃣ **Prediction** | Enter new predictor values to see the predicted Y with intervals. |

        **Step-by-step workflow:**

        1. **Load or edit your data** in the table (Section 1) or use the sidebar controls.
        2. **Select your predictor(s)** in Section 2 — one predictor means *simple regression*;
           two or more means *multiple regression*.
        3. **Read the estimation results** in Section 3: coefficients, p-values, R².
        4. **Inspect the diagnostic plots** in Section 4 to check model fit.
        5. **Make predictions** in Section 5 with confidence and prediction intervals.
        """
    )

    st.subheader("4. Interpreting the Output")
    st.markdown(
        r"""
        After fitting a model you will see:

        - **Coefficient:** the estimated $\beta$ value. A positive coefficient means
          the predictor is associated with a higher Y; negative means lower.
        - **Std. Error:** the uncertainty of the coefficient estimate.
        - **t-value:** coefficient divided by its standard error — larger absolute
          values indicate stronger evidence against a zero effect.
        - **p-value:** the probability of observing a coefficient this large *if the
          true effect were zero*. Values below 0.05 are conventionally treated as
          statistically significant.
        - **R² (R-squared):** the proportion of variance in Y explained by the model.
          Ranges from 0 to 1 — higher is better, but beware of overfitting with many predictors.
        - **Adjusted R²:** R² penalised for the number of predictors — useful when
          comparing models of different sizes.
        - **F-statistic:** tests whether the model as a whole explains a significant
          amount of variance.
        - **Confidence interval:** a range likely to contain the *mean* predicted value.
        - **Prediction interval:** a range likely to contain a *single new observation*
          (always wider than the confidence interval).
        """
    )

    st.subheader("5. Regression Assumptions")
    st.markdown(
        """
        Linear regression makes several assumptions. Violating them can make your
        results unreliable:

        1. **Linearity** — the relationship between X and Y is linear.
        2. **Independence** — observations are independent of one another.
        3. **Homoscedasticity** — the variance of residuals is constant across
           fitted values (look at the residual plot).
        4. **Normality of residuals** — residuals are approximately normally distributed.
        5. **No severe multicollinearity** — predictors are not too highly correlated
           with each other.
        """
    )

    st.subheader("6. Common Pitfalls")
    st.markdown(
        """
        - **Correlation ≠ causation.** A significant coefficient does not prove that
          X *causes* Y.
        - **Extrapolation.** Predicting Y far outside the range of observed X is risky.
        - **Overfitting.** Adding too many predictors can inflate R² without improving
          out-of-sample prediction.
        - **Omitted variables.** If an important predictor is missing, the coefficients
          on included predictors can be biased.
        - **Ignoring assumptions.** Always check residual plots before trusting results.
        """
    )

    st.subheader("7. Quick Reference: Formulas")
    st.markdown(
        r"""
        | Quantity | Formula |
        |---|---|
        | Slope (simple) | $\hat{\beta}_1 = \frac{\sum (X_i - \bar{X})(Y_i - \bar{Y})}{\sum (X_i - \bar{X})^2}$ |
        | Intercept (simple) | $\hat{\beta}_0 = \bar{Y} - \hat{\beta}_1 \bar{X}$ |
        | R² | $1 - \frac{SS_{res}}{SS_{tot}}$ |
        | RMSE | $\sqrt{\frac{1}{n}\sum (Y_i - \hat{Y}_i)^2}$ |
        """
    )

    st.info(
        "💡 **Tip:** Try the default data first, then add or edit rows to see how the "
        "coefficients change. Add a second predictor to explore multiple regression."
    )

# -------------------------------------------------------------------
# Session state initialisation
# -------------------------------------------------------------------
DEFAULT_DF = pd.DataFrame(
    {
        "X1": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        "X2": [2, 4, 5, 4, 5, 7, 8, 9, 10, 12],
        "Y":  [2.1, 4.3, 6.2, 8.1, 10.4, 12.2, 14.1, 16.5, 18.2, 20.1],
    }
)

if "df" not in st.session_state:
    st.session_state.df = DEFAULT_DF.copy()

if "predictors" not in st.session_state:
    st.session_state.predictors = ["X1"]

# -------------------------------------------------------------------
# Sidebar: data management
# -------------------------------------------------------------------
st.sidebar.header("🗂️ Data Management")

with st.sidebar.expander("➕ Add / Remove observations", expanded=False):
    col_a, col_b = st.sidebar.columns(2)
    if col_a.button("Add row (zeros)"):
        new_row = {c: 0.0 for c in st.session_state.df.columns}
        st.session_state.df = pd.concat(
            [st.session_state.df, pd.DataFrame([new_row])], ignore_index=True
        )
        st.rerun()

    if col_b.button("Delete last row") and len(st.session_state.df) > 2:
        st.session_state.df = st.session_state.df.iloc[:-1].reset_index(drop=True)
        st.rerun()

with st.sidebar.expander("🧮 Add a new variable (column)", expanded=False):
    new_col_name = st.text_input("New variable name", value="X3")
    default_vals = ", ".join(["0"] * len(st.session_state.df))
    new_vals_str = st.text_area(
        "Values (comma-separated, one per row)",
        value=default_vals,
        help="Must contain the same number of values as there are rows.",
    )
    if st.button("Add variable"):
        try:
            vals = [float(v.strip()) for v in new_vals_str.split(",") if v.strip() != ""]
            if len(vals) != len(st.session_state.df):
                st.error("Number of values must equal number of rows.")
            elif new_col_name in st.session_state.df.columns:
                st.error("Variable already exists.")
            else:
                st.session_state.df[new_col_name] = vals
                st.rerun()
        except ValueError:
            st.error("Please enter numeric values only.")

with st.sidebar.expander("🗑️ Delete a variable (column)", expanded=False):
    col_to_delete = st.selectbox(
        "Variable to delete",
        options=[c for c in st.session_state.df.columns if c != "Y"],
        index=0,
    )
    if st.button("Delete variable"):
        if col_to_delete in st.session_state.predictors:
            st.session_state.predictors.remove(col_to_delete)
        st.session_state.df = st.session_state.df.drop(columns=[col_to_delete])
        st.rerun()

if st.sidebar.button("🔄 Reset to default data"):
    st.session_state.df = DEFAULT_DF.copy()
    st.session_state.predictors = ["X1"]
    st.rerun()

# -------------------------------------------------------------------
# Main area: data editor
# -------------------------------------------------------------------
st.subheader("1️⃣ Data")
st.info("Edit cells directly in the table below. Add/remove rows using the sidebar.")
edited_df = st.data_editor(
    st.session_state.df,
    num_rows="dynamic",
    use_container_width=True,
    key="data_editor",
)
st.session_state.df = edited_df.copy()

# -------------------------------------------------------------------
# Model configuration
# -------------------------------------------------------------------
st.subheader("2️⃣ Model Specification")

available_predictors = [c for c in st.session_state.df.columns if c != "Y"]
if len(available_predictors) == 0:
    st.warning("Add at least one predictor variable to estimate a model.")
    st.stop()

# Preserve valid selections
valid_default = [p for p in st.session_state.predictors if p in available_predictors]
if not valid_default:
    valid_default = available_predictors[:1]

selected_predictors = st.multiselect(
    "Select predictor variable(s) — one = simple regression, more = multiple regression",
    options=available_predictors,
    default=valid_default,
)
st.session_state.predictors = selected_predictors

if len(selected_predictors) == 0:
    st.warning("Please select at least one predictor.")
    st.stop()

# -------------------------------------------------------------------
# Estimation
# -------------------------------------------------------------------
data = st.session_state.df.dropna(subset=["Y"] + selected_predictors).copy()

if len(data) < len(selected_predictors) + 2:
    st.error("Not enough observations to estimate the model (need more rows than parameters).")
    st.stop()

y = data["Y"]
X = data[selected_predictors]
X_const = sm.add_constant(X)

try:
    model = sm.OLS(y, X_const).fit()
except Exception as e:
    st.error(f"Estimation failed: {e}")
    st.stop()

# -------------------------------------------------------------------
# Display estimates
# -------------------------------------------------------------------
st.subheader("3️⃣ Estimation Results")

col1, col2, col3, col4 = st.columns(4)
col1.metric("R²", f"{model.rsquared:.4f}")
col2.metric("Adjusted R²", f"{model.rsquared_adj:.4f}")
col3.metric("F-statistic", f"{model.fvalue:.2f}" if model.fvalue is not None else "—")
col4.metric("Observations", f"{int(model.nobs)}")

st.markdown("#### Coefficients")
coef_df = pd.DataFrame(
    {
        "Coefficient": model.params,
        "Std. Error": model.bse,
        "t-value": model.tvalues,
        "p-value": model.pvalues,
    }
)
coef_df.index.name = "Variable"
st.dataframe(
    coef_df.style.format("{:.4f}").background_gradient(cmap="Blues", subset=["t-value"]),
    use_container_width=True,
)

# Build equation string
eq_terms = [f"{model.params['const']:.4f}"]
for p in selected_predictors:
    sign = "+" if model.params[p] >= 0 else "−"
    eq_terms.append(f"{sign} {abs(model.params[p]):.4f}·{p}")
st.latex(r"\hat{Y} = " + " ".join(eq_terms).replace("·", r"\cdot "))

with st.expander("Full regression summary"):
    st.text(model.summary().as_text())

# -------------------------------------------------------------------
# Charts
# -------------------------------------------------------------------
st.subheader("4️⃣ Charts")

if len(selected_predictors) == 1:
    pred = selected_predictors[0]
    fig = px.scatter(
        data,
        x=pred,
        y="Y",
        trendline="ols",
        title=f"Simple Regression: Y vs {pred}",
        labels={pred: pred, "Y": "Y"},
    )
    fig.update_layout(template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)

    # Residual plot
    fitted = model.fittedvalues
    resid = model.resid
    fig_res = px.scatter(
        x=fitted,
        y=resid,
        labels={"x": "Fitted values", "y": "Residuals"},
        title="Residuals vs Fitted",
    )
    fig_res.add_hline(y=0, line_dash="dash", line_color="red")
    fig_res.update_layout(template="plotly_white")
    st.plotly_chart(fig_res, use_container_width=True)

else:
    tab1, tab2 = st.tabs(["Actual vs Fitted", "Partial Effects"])

    with tab1:
        fit_df = pd.DataFrame(
            {"Actual": y.values, "Fitted": model.fittedvalues.values}
        )
        fig = px.scatter(
            fit_df,
            x="Fitted",
            y="Actual",
            title="Actual vs Fitted Values",
        )
        lo = min(fit_df.min().min(), fit_df.min().min())
        hi = max(fit_df.max().max(), fit_df.max().max())
        fig.add_trace(
            go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines",
                       name="45° line", line=dict(dash="dash", color="red"))
        )
        fig.update_layout(template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        for p in selected_predictors:
            fig_p = px.scatter(
                data,
                x=p,
                y="Y",
                trendline="ols",
                title=f"Y vs {p} (other predictors held constant in model)",
            )
            fig_p.update_layout(template="plotly_white")
            st.plotly_chart(fig_p, use_container_width=True)

# -------------------------------------------------------------------
# Prediction
# -------------------------------------------------------------------
st.subheader("5️⃣ Prediction")

st.markdown("Enter values for each predictor to obtain the predicted value of **Y**:")
pred_inputs = {}
cols = st.columns(min(len(selected_predictors), 3))
for i, p in enumerate(selected_predictors):
    pred_inputs[p] = cols[i % 3].number_input(
        f"{p}", value=float(data[p].mean()), format="%.4f", key=f"pred_{p}"
    )

if st.button("🔮 Predict Y", type="primary"):
    x_new = np.array([pred_inputs[p] for p in selected_predictors])
    x_new_const = np.concatenate([[1.0], x_new])
    y_hat = float(x_new_const @ model.params.values)

    # Confidence / prediction intervals
    try:
        pred_res = model.get_prediction(x_new_const).summary_frame(alpha=0.05)
        ci_low = float(pred_res["mean_ci_lower"].iloc[0])
        ci_high = float(pred_res["mean_ci_upper"].iloc[0])
        pi_low = float(pred_res["obs_ci_lower"].iloc[0])
        pi_high = float(pred_res["obs_ci_upper"].iloc[0])

        st.success(f"### Predicted Y: **{y_hat:.4f}**")
        c1, c2 = st.columns(2)
        c1.info(f"95% CI for mean: [{ci_low:.4f}, {ci_high:.4f}]")
        c2.info(f"95% Prediction interval: [{pi_low:.4f}, {pi_high:.4f}]")
    except Exception:
        st.success(f"### Predicted Y: **{y_hat:.4f}**")

    # Show calculation breakdown
    with st.expander("Show calculation"):
        terms = [f"{model.params['const']:.4f}"]
        for p in selected_predictors:
            terms.append(f"({model.params[p]:.4f} × {pred_inputs[p]:.4f})")
        st.write("Ŷ = " + " + ".join(terms) + f" = {y_hat:.4f}")

st.caption(
    "Educational tool — regression estimates use ordinary least squares via statsmodels."
)