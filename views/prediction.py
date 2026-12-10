"""Credit Risk Prediction: live scoring with the calibrated XGBoost bundle."""
import pandas as pd
import streamlit as st

from dashboard import charts, theme, ui
from dashboard.config import GRADE_ORDER, HOME_LABELS, INTENT_LABELS
from dashboard.data import load_clean
from dashboard.model import DEFAULTS, PRESETS, explain, pretty_name, predict, require_bundle

FIELDS = list(DEFAULTS)


# ----------------------------------------------------------------------------
# Session state: widgets live under `in_<field>`; a plain dict survives page switches
# (Streamlit drops widget state for widgets that aren't rendered on the current page).
# ----------------------------------------------------------------------------
def _store() -> dict:
    return st.session_state.setdefault("_inputs", dict(DEFAULTS))


def _init_state() -> None:
    store = _store()
    for k in FIELDS:
        st.session_state.setdefault(f"in_{k}", store.get(k, DEFAULTS[k]))


def _apply_preset(name: str) -> None:
    values = DEFAULTS if name == "Reset" else PRESETS[name]
    for k, v in values.items():
        st.session_state[f"in_{k}"] = v


def _dataset_context(inp: dict) -> list[tuple[str, str]]:
    """Historical default rates for segments matching the applicant (descriptive only)."""
    try:
        df, _ = load_clean()
    except Exception:
        return []
    out = []
    for label, mask in [
        (f"Grade {inp['grade']}", df["loan_grade"].astype(str) == inp["grade"]),
        (f"{INTENT_LABELS[inp['intent']]} loans", df["loan_intent"] == inp["intent"]),
        (f"{HOME_LABELS[inp['home']]} (home)", df["person_home_ownership"] == inp["home"]),
        ("Prior default on file" if inp["prior"] == "Y" else "No prior default", df["cb_person_default_on_file"] == inp["prior"]),
    ]:
        sub = df[mask]
        if len(sub):
            out.append((f"{label} · historical default rate", f"{sub['loan_status'].mean():.1%}  (n={len(sub):,})"))
    return out


def render() -> None:
    bundle = require_bundle()
    _init_state()

    ui.page_header(
        "Credit risk prediction",
        "Score an applicant with the calibrated XGBoost model, see the decision against the cost-based "
        "threshold, and understand which factors drive it.",
        eyebrow="Assessment")

    # ---- quick start -----------------------------------------------------------------------
    b1, b2, b3, _ = st.columns([1, 1, 1, 1.4], gap="small")
    b1.button("Low-risk example", icon=":material/verified:", on_click=_apply_preset,
              args=("Low-risk example",), width="stretch")
    b2.button("High-risk example", icon=":material/warning:", on_click=_apply_preset,
              args=("High-risk example",), width="stretch")
    b3.button("Reset", icon=":material/restart_alt:", on_click=_apply_preset, args=("Reset",), width="stretch")

    left, right = st.columns([5, 6], gap="large")

    # ---- inputs ----------------------------------------------------------------------------
    with left:
        with ui.card("applicant"):
            st.markdown("##### Applicant information")
            a1, a2 = st.columns(2)
            age = a1.number_input("Age", 18, 100, key="in_age", help="Applicant age in years.")
            income = a2.number_input("Annual income ($)", 4000, 2_000_000, step=1000, key="in_income")
            a3, a4 = st.columns(2)
            emp = a3.number_input("Employment length (years)", 0.0, 60.0, step=0.5, key="in_emp")
            hist = a4.number_input("Credit history (years)", 2, 30, key="in_hist",
                                   help="Length of the applicant's credit history.")
            a5, a6 = st.columns(2)
            home = a5.selectbox("Home ownership", list(HOME_LABELS), key="in_home",
                                format_func=HOME_LABELS.get)
            prior = a6.selectbox("Previous default on file?", ["N", "Y"], key="in_prior",
                                 format_func=lambda v: "Yes" if v == "Y" else "No")

        with ui.card("loan"):
            st.markdown("##### Loan information")
            l1, l2 = st.columns(2)
            amt = l1.number_input("Loan amount ($)", 500, 35000, step=500, key="in_amt")
            rate = l2.number_input("Interest rate (%)", 1.0, 40.0, step=0.1, key="in_rate")
            l3, l4 = st.columns(2)
            intent = l3.selectbox("Loan purpose", list(INTENT_LABELS), key="in_intent",
                                  format_func=INTENT_LABELS.get)
            grade = l4.select_slider("Loan grade (A = best)", options=GRADE_ORDER, key="in_grade")

        inp = dict(age=age, income=income, emp=emp, home=home, hist=hist, amt=amt, rate=rate,
                   intent=intent, grade=grade, prior=prior)
        _store().update(inp)

        lti = amt / income
        if emp > age - 14:
            st.warning("Employment length looks impossible for this age. The model was trained only on "
                       "records where employment length ≤ age − 14.")
        if lti > 1:
            st.warning("Loan is larger than annual income. This is far outside typical training data.")

    # ---- prediction (identical pipeline to the original app) ---------------------------------------
    try:
        res = predict(bundle, inp)
    except Exception as exc:
        with right:
            st.error(f"The model could not score these inputs ({type(exc).__name__}: {exc}).")
        st.stop()

    prob, threshold, risk, features = res["prob"], res["threshold"], res["risk"], res["features"]
    color = theme.RISK_COLORS[risk["key"]]
    margin = (prob - threshold) * 100

    with right:
        with ui.card("result"):
            st.markdown(
                f'<div class="cl-verdict"><div>{ui.badge(risk["label"].upper(), color)}</div>'
                f'<div style="text-align:right"><div class="t">{risk["verdict"]}</div>'
                f'<div class="s">Flagged when probability ≥ {threshold:.1%}</div></div></div>',
                unsafe_allow_html=True)
            ui.chart(charts.risk_gauge(prob, threshold, color), key="gauge")
            st.markdown(ui.mini_stats([
                ("Probability", f"{prob:.1%}"),
                ("Threshold", f"{threshold:.1%}"),
                ("Loan-to-income", f"{lti:.0%}"),
                ("vs. threshold", f"{margin:+.1f} pp"),
            ]), unsafe_allow_html=True)
            st.caption(f"Bands: low < {threshold * 0.5:.1%} · borderline {threshold * 0.5:.1%}–{threshold:.1%} · "
                       f"high ≥ {threshold:.1%}. The gauge needle line marks the decision threshold.")

        t_drivers, t_summary, t_inputs = st.tabs(["What drives this score", "Applicant summary", "Model inputs"])

        with t_drivers:
            factors = explain(bundle["model"], features)
            if factors:
                pairs = [(pretty_name(n), float(v)) for n, v in factors]
                ui.chart(charts.contribution_bars(
                    pairs, "Top factors for this applicant",
                    "Red raises default risk · teal lowers it"), key="contrib")
                up = [p for p in pairs if p[1] > 0]
                down = [p for p in pairs if p[1] < 0]
                bits = []
                if up:
                    bits.append(f"largest upward driver: **{max(up, key=lambda p: p[1])[0]}**")
                if down:
                    bits.append(f"largest protective factor: **{min(down, key=lambda p: p[1])[0]}**")
                if bits:
                    st.markdown("Reading: " + " · ".join(bits) + ".")
                st.caption("Contributions are the XGBoost trees' per-feature contributions in log-odds "
                           "(same idea as SHAP), averaged over the calibration folds. They explain the raw "
                           "model score; the probability above is the calibrated version of it.")
            else:
                st.info("Feature explanation isn't available for this model structure.")

        with t_summary:
            st.markdown(ui.definition_grid([
                ("Age", f"{age} years"), ("Annual income", f"${income:,.0f}"),
                ("Employment length", f"{emp:g} years"), ("Credit history", f"{hist} years"),
                ("Home ownership", HOME_LABELS[home]), ("Prior default", "Yes" if prior == "Y" else "No"),
                ("Loan amount", f"${amt:,.0f}"), ("Interest rate", f"{rate:.1f}%"),
                ("Loan purpose", INTENT_LABELS[intent]), ("Loan grade", grade),
                ("Loan-to-income", f"{lti:.1%}"),
            ]), unsafe_allow_html=True)
            ctx = _dataset_context(inp)
            if ctx:
                st.markdown("**Dataset context** (descriptive, not used for the score)")
                st.markdown(ui.definition_grid(ctx), unsafe_allow_html=True)

        with t_inputs:
            frame = pd.DataFrame({
                "Feature": list(features.columns),
                "Value": [f"{v:,.4g}" if isinstance(v, (int, float)) else str(v) for v in features.iloc[0]],
            })
            st.dataframe(frame, hide_index=True, width="stretch")
            st.caption("Exactly what the model receives, after `add_features()` and in the column order "
                       "stored in the bundle (`feature_cols`).")

    with st.expander("How does this work?"):
        st.markdown(
            """
1. Your inputs are turned into the same features used in training (including log-income and
   interest-rate × loan-to-income).
2. A tuned **XGBoost** model scores the applicant, and a **sigmoid calibration** step converts the raw score
   into a realistic default probability.
3. The probability is compared with a **cost-based threshold**: missing a defaulter is treated as
   several times worse than wrongly rejecting a good applicant, so the model errs on the side of caution.
4. The factor bars come from the model's per-feature contributions for this specific applicant.

**Limitations:** public, likely simulated dataset; loan grade and interest rate come from the lender's
own underwriting; age is a sensitive attribute in real credit decisions. Learning project only.
""")
