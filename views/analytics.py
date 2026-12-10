"""Data Analytics: filterable, segment-level default analysis on the cleaned training data."""
import numpy as np
import streamlit as st

from dashboard import charts, ui
from dashboard.config import GRADE_ORDER, HOME_LABELS, INTENT_LABELS
from dashboard.data import MIN_SEGMENT, default_rate, require_clean, segment_rates

INCOME_STEPS = {"$0": 0, "$20k": 20_000, "$30k": 30_000, "$40k": 40_000, "$50k": 50_000, "$60k": 60_000,
                "$75k": 75_000, "$100k": 100_000, "$150k": 150_000, "$200k": 200_000, "No cap": np.inf}
INCOME_LABELS = list(INCOME_STEPS)


def _reset_filters(age_max: int) -> None:
    st.session_state["f_grade"] = list(GRADE_ORDER)
    st.session_state["f_intent"] = list(INTENT_LABELS.values())
    st.session_state["f_home"] = list(HOME_LABELS.values())
    st.session_state["f_age"] = (18, age_max)
    st.session_state["f_income"] = (INCOME_LABELS[0], INCOME_LABELS[-1])


def render() -> None:
    df, _ = require_clean()
    age_max = int(df["person_age"].max())

    ui.page_header(
        "Data analytics",
        "Where do defaults concentrate? Explore the 32,341 cleaned loans the model was trained on, "
        "filter any segment, and compare it with the overall portfolio.",
        eyebrow="Analytics")

    # ---- filters ---------------------------------------------------------------------------
    for key, default in [("f_grade", list(GRADE_ORDER)), ("f_intent", list(INTENT_LABELS.values())),
                         ("f_home", list(HOME_LABELS.values())), ("f_age", (18, age_max)),
                         ("f_income", (INCOME_LABELS[0], INCOME_LABELS[-1]))]:
        st.session_state.setdefault(key, default)

    with ui.card("filters"):
        top = st.columns([6, 1], vertical_alignment="center")
        top[0].markdown("##### Filters")
        top[1].button("Reset", icon=":material/restart_alt:", on_click=_reset_filters, args=(age_max,), width="stretch")
        f1, f2, f3 = st.columns(3)
        grades = f1.multiselect("Loan grade", GRADE_ORDER, key="f_grade")
        intents = f2.multiselect("Loan purpose", list(INTENT_LABELS.values()), key="f_intent")
        homes = f3.multiselect("Home ownership", list(HOME_LABELS.values()), key="f_home")
        f4, f5 = st.columns(2)
        age_lo, age_hi = f4.slider("Age", 18, age_max, key="f_age")
        inc_lo, inc_hi = f5.select_slider("Annual income", options=INCOME_LABELS, key="f_income")

    mask = (df["loan_grade"].astype(str).isin(grades) & df["intent_label"].isin(intents)
            & df["home_label"].isin(homes) & df["person_age"].between(age_lo, age_hi)
            & (df["person_income"] >= INCOME_STEPS[inc_lo]) & (df["person_income"] <= INCOME_STEPS[inc_hi]))
    view = df[mask]
    overall = default_rate(df)

    if len(view) < MIN_SEGMENT:
        st.warning(f"Only {len(view)} loans match these filters. Widen the selection to see reliable charts.")
        st.stop()

    delta = default_rate(view) - overall
    ui.kpi_grid([
        dict(label="Loans in selection", value=f"{len(view):,}", sub=f"{len(view) / len(df):.1%} of the cleaned dataset",
             icon="database", tone="indigo"),
        dict(label="Selection default rate", value=f"{default_rate(view):.1%}",
             sub=f"{delta * 100:+.1f} pp vs. overall {overall:.1%}", icon="percent",
             tone="red" if delta > 0.005 else "teal" if delta < -0.005 else "slate"),
        dict(label="Avg loan amount", value=f"${view['loan_amnt'].mean():,.0f}", sub="Mean requested amount",
             icon="dollar", tone="blue"),
        dict(label="Avg interest rate", value=f"{view['loan_int_rate'].mean():.2f}%", sub="Loans with a recorded rate",
             icon="trend", tone="amber"),
    ])
    st.caption(f"Dashed lines show the overall default rate of the full cleaned dataset ({overall:.1%}). "
               f"Faded markers mean fewer than {MIN_SEGMENT} loans, so treat them with caution.")

    tab_seg, tab_rel, tab_drv = st.tabs(["Segments", "Relationships", "Risk drivers"])

    # ---- segments --------------------------------------------------------------------------
    with tab_seg:
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            ui.chart_card(charts.rate_bar(segment_rates(view, "age_group"), "age_group", overall,
                                          "Default rate by age group", "Share of loans that defaulted"), "an-age")
        with c2:
            ui.chart_card(charts.rate_bar(segment_rates(view, "income_group"), "income_group", overall,
                                          "Default rate by income group", "Annual income bands"), "an-income")
        c3, c4 = st.columns(2, gap="medium")
        with c3:
            ui.chart_card(charts.rate_bar(segment_rates(view, "loan_grade"), "loan_grade", overall,
                                          "Default rate by loan grade", "A = best underwriting grade"), "an-grade")
        with c4:
            ui.chart_card(charts.rate_bar(segment_rates(view, "intent_label"), "intent_label", overall,
                                          "Default rate by loan purpose", "Sorted from lowest to highest",
                                          horizontal=True), "an-purpose")
        c5, c6 = st.columns(2, gap="medium")
        with c5:
            ui.chart_card(charts.rate_bar(segment_rates(view, "home_label"), "home_label", overall,
                                          "Default rate by home ownership", "Housing status of the applicant"), "an-home")
        with c6:
            prior = segment_rates(view.assign(prior=view["cb_person_default_on_file"].map({"Y": "Prior default", "N": "No prior default"})), "prior")
            ui.chart_card(charts.rate_bar(prior, "prior", overall, "Default rate by credit-bureau default flag",
                                          "Has the applicant defaulted before?"), "an-prior")

    # ---- relationships ---------------------------------------------------------------------
    with tab_rel:
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            ui.chart_card(charts.scatter_loan_income(
                view, "Loan amount vs. income", "Random sample of up to 4,000 loans · hover for details"), "an-scatter")
        with c2:
            ui.chart_card(charts.rate_line(segment_rates(view, "rate_band"), "rate_band", overall,
                                           "Interest rate vs. default rate",
                                           "Marker size = number of loans · loans without a rate excluded",
                                           x_title="Interest rate band"), "an-rate")
        c3, c4 = st.columns(2, gap="medium")
        with c3:
            ui.chart_card(charts.rate_line(segment_rates(view, "cb_person_cred_hist_length"),
                                           "cb_person_cred_hist_length", overall,
                                           "Credit history length vs. default rate",
                                           "Marker size = number of loans",
                                           x_title="Credit history (years)"), "an-hist")
        with c4:
            ui.chart_card(charts.overlay_hist(view, "loan_int_rate", "Interest rate distribution by outcome",
                                              "Each group normalised to 100%", nbins=36), "an-rate-hist")

    # ---- risk drivers ----------------------------------------------------------------------
    with tab_drv:
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            ui.chart_card(charts.heatmap_rates(view, "loan_grade", "lti_band", "Default rate: grade × loan-to-income",
                                               f"Cells with fewer than {MIN_SEGMENT} loans are left blank"), "an-heat")
        with c2:
            ui.chart_card(charts.box_by_group(view, "loan_grade", "loan_int_rate", "Interest rate by grade and outcome",
                                              "Box = middle 50% · line = median", y_title="Interest rate",
                                              y_suffix="%"), "an-box-rate")
        v2 = view.assign(lti_pct=view["loan_percent_income"] * 100)
        ui.chart_card(charts.box_by_group(v2, "loan_grade", "lti_pct", "Loan-to-income ratio by grade and outcome",
                                          "Within every grade, defaulted loans tend to be larger relative to income",
                                          y_title="Loan-to-income", y_suffix="%"), "an-box-lti")
        st.caption("Heatmap and box plots show association in historical data, not causation.")
