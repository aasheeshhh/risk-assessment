"""Model bundle loading and the prediction / explanation pipeline.

`pretty_name`, `explain` and the prediction steps are carried over unchanged from the original
app.py so behaviour is identical. Only the surrounding UI has been redesigned.
"""
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

from credit_features import add_features

from .config import BUNDLE_PATH


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model…")
def load_bundle():
    return joblib.load(BUNDLE_PATH)


def require_bundle():
    """Return the bundle, or show a friendly error and stop the page."""
    try:
        return load_bundle()
    except FileNotFoundError:
        st.error(f"`{BUNDLE_PATH.name}` not found. Run `Credit_Risk_Final.ipynb` first and keep the "
                 "generated files next to `app.py`.")
        st.stop()
    except Exception as exc:  # e.g. incompatible scikit-learn / xgboost versions
        st.error(f"The model bundle could not be loaded ({type(exc).__name__}: {exc}). "
                 "Install the versions listed in `requirements.txt`.")
        st.stop()


# ----------------------------------------------------------------------------
# Helpers (unchanged from the original app)
# ----------------------------------------------------------------------------
def pretty_name(feat: str) -> str:
    labels = {
        "person_age": "Age", "person_income": "Income", "person_emp_length": "Employment length",
        "loan_amnt": "Loan amount", "loan_int_rate": "Interest rate",
        "loan_percent_income": "Loan-to-income ratio", "cb_person_cred_hist_length": "Credit history length",
        "log_income": "Income (log scale)", "income_per_cred_year": "Income per credit-history year",
        "int_rate_x_lti": "Interest rate × loan-to-income",
    }
    if feat in labels:
        return labels[feat]
    for prefix, label in [("person_home_ownership_", "Home ownership: "), ("loan_intent_", "Purpose: "),
                          ("loan_grade_", "Loan grade: "), ("cb_person_default_on_file_", "Prior default on file: ")]:
        if feat.startswith(prefix):
            return label + feat[len(prefix):].title()
    return feat


def explain(model, features: pd.DataFrame, top_k: int = 6):
    """Per-feature contributions (log-odds) from the XGBoost trees inside the calibrated model.

    Averaged over the cross-validation copies that CalibratedClassifierCV trains. Returns a list of
    (name, contribution) sorted by absolute size, or None if the structure isn't as expected.
    """
    try:
        contribs, names = [], None
        for cc in model.calibrated_classifiers_:
            pipe = getattr(cc, "estimator", None) or getattr(cc, "base_estimator")
            pre = pipe.named_steps["preprocessor"]
            booster = pipe.named_steps["classifier"].get_booster()
            xt = pre.transform(features)
            c = booster.predict(xgb.DMatrix(np.asarray(xt, dtype=float)), pred_contribs=True)[0, :-1]
            contribs.append(c)
            names = pre.get_feature_names_out()
            row = np.asarray(xt, dtype=float)[0]
        mean_c = np.mean(contribs, axis=0)
        cat_prefixes = ("person_home_ownership_", "loan_intent_", "loan_grade_", "cb_person_default_on_file_")
        pairs = []
        for n, v, x in zip(names, mean_c, row):
            if n.startswith("missingindicator"):
                continue
            if n.startswith(cat_prefixes) and x == 0:   # skip one-hot columns for categories NOT chosen
                continue
            pairs.append((n, v))
        pairs.sort(key=lambda p: abs(p[1]), reverse=True)
        return pairs[:top_k]
    except Exception:
        return None


# ----------------------------------------------------------------------------
# Inputs, presets and prediction
# ----------------------------------------------------------------------------
DEFAULTS = dict(age=30, income=55000, emp=4.0, home="RENT", hist=4,
                amt=10000, rate=11.0, intent="PERSONAL", grade="B", prior="N")
PRESETS = {
    "Low-risk example": dict(age=38, income=95000, emp=10.0, home="MORTGAGE", hist=12,
                             amt=7000, rate=7.5, intent="HOMEIMPROVEMENT", grade="A", prior="N"),
    "High-risk example": dict(age=24, income=28000, emp=1.0, home="RENT", hist=2,
                              amt=18000, rate=16.5, intent="MEDICAL", grade="E", prior="Y"),
}


def predict(bundle: dict, inp: dict) -> dict:
    """Run the exact original pipeline for one applicant.

    raw row -> add_features() -> columns in bundle["feature_cols"] order -> predict_proba().
    The decision threshold is always read from the bundle.
    """
    model = bundle["model"]
    threshold = float(bundle["threshold"])
    feature_cols = bundle["feature_cols"]

    lti = inp["amt"] / inp["income"]
    raw = pd.DataFrame([{
        "person_age": inp["age"], "person_income": inp["income"], "person_emp_length": inp["emp"],
        "loan_amnt": inp["amt"], "loan_int_rate": inp["rate"], "loan_percent_income": round(lti, 2),
        "cb_person_cred_hist_length": inp["hist"], "person_home_ownership": inp["home"],
        "loan_intent": inp["intent"], "loan_grade": inp["grade"], "cb_person_default_on_file": inp["prior"],
    }])
    features = add_features(raw)[feature_cols]
    prob = float(model.predict_proba(features)[0, 1])
    return {"prob": prob, "threshold": threshold, "lti": lti, "features": features,
            "risk": classify(prob, threshold)}


def classify(prob: float, threshold: float) -> dict:
    """Same three bands as the original app: >= threshold, >= threshold/2, below."""
    if prob >= threshold:
        return dict(key="high", label="High risk", verdict="Flag for review / reject")
    if prob >= threshold * 0.5:
        return dict(key="mid", label="Borderline risk", verdict="Borderline, approve with caution")
    return dict(key="low", label="Low risk", verdict="Approve")


def classifier_params(bundle: dict) -> dict:
    """Hyper-parameters of the tuned XGBoost inside the calibrated model (shown on the About page)."""
    try:
        cc = bundle["model"].calibrated_classifiers_[0]
        pipe = getattr(cc, "estimator", None) or getattr(cc, "base_estimator")
        p = pipe.named_steps["classifier"].get_params()
        keys = ["n_estimators", "max_depth", "learning_rate", "subsample", "colsample_bytree",
                "min_child_weight", "gamma", "scale_pos_weight"]
        return {k: p[k] for k in keys if p.get(k) is not None}
    except Exception:
        return {}
