"""About the project: objective, data, method, threshold strategy and limitations."""
import pandas as pd
import streamlit as st

from dashboard import ui
from dashboard.config import FINAL_KEY, NOTEBOOK_FACTS
from dashboard.data import require_clean, require_metrics, require_raw
from dashboard.model import classifier_params, require_bundle

COLUMNS = [
    ("person_age", "Applicant age in years", "numeric"),
    ("person_income", "Annual income (USD)", "numeric"),
    ("person_home_ownership", "RENT, MORTGAGE, OWN or OTHER", "categorical"),
    ("person_emp_length", "Employment length in years", "numeric"),
    ("loan_intent", "Stated purpose of the loan", "categorical"),
    ("loan_grade", "Lender's underwriting grade, A (best) to G", "categorical"),
    ("loan_amnt", "Requested loan amount (USD)", "numeric"),
    ("loan_int_rate", "Interest rate on the loan (%)", "numeric"),
    ("loan_status", "Target: 1 = defaulted, 0 = repaid", "target"),
    ("loan_percent_income", "Loan amount divided by annual income", "numeric"),
    ("cb_person_default_on_file", "Prior default on the credit-bureau file (Y/N)", "categorical"),
    ("cb_person_cred_hist_length", "Credit history length in years", "numeric"),
]


def render() -> None:
    raw = require_raw()
    clean, log = require_clean()
    metrics = require_metrics()
    bundle = require_bundle()
    final = metrics[FINAL_KEY]
    threshold = float(bundle["threshold"])
    cost_fn, cost_fp = bundle.get("cost_fn", 5), bundle.get("cost_fp", 1)
    params = classifier_params(bundle)

    ui.page_header(
        "About the project",
        "An end-to-end credit default model: data cleaning, feature engineering, tuned and calibrated "
        "XGBoost, and a cost-based decision rule, wrapped in an analytics dashboard.",
        eyebrow="Documentation")

    st.warning("**Educational portfolio project.** This is not a real lending decision system. It was built on a "
               "public, likely simulated dataset and must not be used to approve or reject real applicants.",
               icon=":material/info:")

    t_obj, t_data, t_ml, t_thr, t_lim = st.tabs(
        ["Objective", "Dataset", "Machine learning", "Decision threshold", "Limitations"])

    # ---------------------------------------------------------------------------------------
    with t_obj:
        st.markdown(
            "**Goal:** estimate the probability that a loan applicant will default (`loan_status = 1`) and turn "
            "that probability into a decision rule a lender could act on.")
        ui.flow([
            ("Clean", "Validate rows, remove impossible values and duplicates, log every removal."),
            ("Engineer", "Add log-income, income per credit-history year, rate × loan-to-income."),
            ("Compare & tune", "Benchmark models with 5-fold CV, then tune XGBoost with randomised search."),
            ("Calibrate", "Sigmoid calibration so scores behave like real probabilities."),
            ("Decide", "Pick the threshold that minimises expected cost, not the one that maximises accuracy."),
            ("Explain", "Per-applicant feature contributions from the XGBoost trees."),
        ])
        ui.kpi_grid([
            dict(label="ROC-AUC", value=f"{final['roc_auc']:.1%}", sub="Held-out test set", icon="trend", tone="teal"),
            dict(label="Recall at threshold", value=f"{final['recall']:.1%}", sub=f"Threshold {threshold:.0%}", icon="shield", tone="indigo"),
            dict(label="Brier score", value=f"{final['brier']:.4f}", sub="Calibrated probabilities", icon="bar", tone="amber"),
        ])

    # ---------------------------------------------------------------------------------------
    with t_data:
        miss = raw[["person_emp_length", "loan_int_rate"]].isna().sum()
        ui.kpi_grid([
            dict(label="Raw records", value=f"{len(raw):,}", sub="Rows in the CSV", icon="database", tone="indigo"),
            dict(label="After cleaning", value=f"{len(clean):,}", sub=f"{len(clean) / len(raw):.1%} kept · used for training", icon="check", tone="teal"),
            dict(label="Default rate", value=f"{clean['loan_status'].mean():.1%}", sub="Class imbalance → recall & PR-AUC matter", icon="percent", tone="red"),
            dict(label="Missing values", value=f"{int(miss.sum()):,}",
                 sub=f"{int(miss['loan_int_rate']):,} interest rate · {int(miss['person_emp_length']):,} employment length (imputed in-pipeline)",
                 icon="alert", tone="amber"),
        ])
        c1, c2 = st.columns([3, 2], gap="medium")
        with c1:
            st.markdown("##### Data dictionary")
            st.dataframe(pd.DataFrame(COLUMNS, columns=["Column", "Description", "Type"]),
                         hide_index=True, width="stretch")
        with c2:
            st.markdown("##### Cleaning log")
            st.dataframe(log, hide_index=True, width="stretch",
                         column_config={"Rows remaining": st.column_config.NumberColumn(format="%d"),
                                        "Removed": st.column_config.NumberColumn(format="%d")})
            st.caption("Replicates the notebook's cleaning cell exactly, so counts match training.")

    # ---------------------------------------------------------------------------------------
    with t_ml:
        st.markdown("##### Pipeline")
        ui.flow([
            ("Raw input", "11 applicant and loan fields."),
            ("add_features()", "3 engineered columns → 14 model features."),
            ("Preprocessing", "Median impute + missing flags; one-hot encode categories."),
            ("Tuned XGBoost", "Gradient-boosted trees, class-weighted."),
            ("Sigmoid calibration", "Scores → probabilities (5-fold)."),
            ("Threshold", f"Flag when p ≥ {threshold:.0%}."),
        ])
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            with ui.card("fe"):
                st.markdown("##### Feature engineering")
                st.dataframe(pd.DataFrame([
                    ("log_income", "log1p(person_income)", "Tames the heavy right tail of income."),
                    ("income_per_cred_year", "income ÷ max(credit history, 1)", "Income relative to credit maturity."),
                    ("int_rate_x_lti", "interest rate × loan-to-income", "Expensive loans that are also large for the borrower."),
                ], columns=["Feature", "Formula", "Why"]), hide_index=True, width="stretch")
                st.caption("The same `add_features()` function is used in training and in this app, so there is no "
                           "train/serve skew.")
        with c2:
            with ui.card("training"):
                st.markdown("##### Training and calibration")
                cv = NOTEBOOK_FACTS["cv_baselines"]
                st.markdown(
                    f"- Stratified 80/20 split (`random_state=42`); all tuning on the training part only.\n"
                    f"- {NOTEBOOK_FACTS['cv_folds']}-fold CV baselines (ROC-AUC): logistic regression "
                    f"{cv['Logistic Regression']['roc_auc']:.3f}, random forest {cv['Random Forest']['roc_auc']:.3f}, "
                    f"default XGBoost {cv['XGBoost (default)']['roc_auc']:.3f}.\n"
                    f"- XGBoost tuned with {NOTEBOOK_FACTS['search_iterations']} randomised-search iterations on PR-AUC.\n"
                    f"- `CalibratedClassifierCV(method=\"sigmoid\", cv=5)` wraps the tuned model; test Brier score "
                    f"{metrics['XGBoost tuned (0.5)']['brier']:.4f} → {final['brier']:.4f}.")
        if params:
            with st.expander("Tuned XGBoost hyper-parameters (read from the saved model)"):
                st.dataframe(pd.DataFrame({"Parameter": list(params), "Value": [f"{v:.4g}" if isinstance(v, float) else str(v) for v in params.values()]}),
                             hide_index=True, width="stretch")
        st.markdown("##### Explanations")
        st.markdown("The Prediction page shows each factor's contribution (in log-odds) from the XGBoost "
                    "trees' built-in `pred_contribs`, averaged across the five calibration folds. It is the same "
                    "idea as SHAP and explains the raw score for one applicant.")

    # ---------------------------------------------------------------------------------------
    with t_thr:
        st.markdown(
            f"A default probability needs a rule to become a decision. Approving someone who defaults usually costs "
            f"a lender far more than rejecting someone who would have repaid, so the notebook assumes a missed "
            f"default costs **{cost_fn}×** a wrongly rejected applicant and scans thresholds from 0.02 to 0.98 on "
            f"out-of-fold training predictions.")
        ui.kpi_grid([
            dict(label="Cost-optimal threshold", value=f"{threshold:.2f}", sub=f"{cost_fn}:{cost_fp} cost ratio · used by the app", icon="target", tone="indigo"),
            dict(label="F1-optimal threshold", value=f"{NOTEBOOK_FACTS['f1_optimal_threshold']:.3f}", sub="Would favour precision; not used", icon="scale", tone="slate"),
            dict(label="Borderline band", value=f"{threshold * 0.5:.1%} – {threshold:.1%}", sub="UI convention: half the threshold up to it", icon="alert", tone="amber"),
        ])
        st.markdown(
            "The three risk labels in the app follow the original design: **High risk** when the probability is at or "
            "above the threshold, **Borderline** between half the threshold and the threshold, **Low risk** below. "
            "The threshold itself is always read from the model bundle, never hard-coded.")

    # ---------------------------------------------------------------------------------------
    with t_lim:
        no_gr = NOTEBOOK_FACTS["ablation_no_grade_rate_roc_auc"]
        full = NOTEBOOK_FACTS["ablation_full_roc_auc"]
        st.markdown(
            f"""
- **Public, likely simulated data.** Results may not transfer to a real portfolio.
- **Underwriting signals dominate.** Loan grade and interest rate come from the lender's own assessment. Removing
  them drops cross-validated ROC-AUC from {full:.3f} to {no_gr:.3f}, so the model partly re-learns a prior risk judgement.
- **Sensitive attributes.** Age is used as a feature. In real credit decisions this raises fairness and legal concerns;
  no fairness audit was performed.
- **Assumed costs.** The {cost_fn}:{cost_fp} cost ratio is an assumption. A different business trade-off moves the threshold.
- **No temporal validation.** The split is random, not out-of-time, so performance under economic change is unknown.
- **Threshold tuned on training predictions.** Test-set diagnostics on the Performance page are informative but were not used to choose it.
- **Not a decision system.** There is no human review workflow, adverse-action reasoning or regulatory compliance.
""")
