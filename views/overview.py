"""Overview dashboard: dataset-level KPIs and distributions (full 32,581-row CSV)."""
from html import escape

import streamlit as st

from dashboard import charts, ui
from dashboard.config import GRADE_ORDER
from dashboard.data import require_raw, segment_rates


def render() -> None:
    df = require_raw()
    ui.page_header(
        "Portfolio overview",
        "A snapshot of the 32,581 historical loans behind the model: who borrows, how much, "
        "and where defaults concentrate.",
        eyebrow="Dashboard")

    n = len(df)
    n_def = int(df["loan_status"].sum())
    n_ok = n - n_def
    rate_known = df["loan_int_rate"].notna().sum()

    ui.kpi_grid([
        dict(label="Total records", value=f"{n:,}", sub="Loan applications in the dataset", icon="database", tone="indigo"),
        dict(label="Overall default rate", value=f"{n_def / n:.1%}", sub="Share of loans that defaulted", icon="percent", tone="red"),
        dict(label="Defaulted loans", value=f"{n_def:,}", sub="loan_status = 1", icon="alert", tone="red"),
        dict(label="Non-defaulted loans", value=f"{n_ok:,}", sub="loan_status = 0", icon="check", tone="teal"),
        dict(label="Average loan amount", value=f"${df['loan_amnt'].mean():,.0f}", sub=f"Median ${df['loan_amnt'].median():,.0f}", icon="dollar", tone="blue"),
        dict(label="Average interest rate", value=f"{df['loan_int_rate'].mean():.2f}%",
             sub=f"Across {rate_known:,} loans with a recorded rate", icon="trend", tone="amber"),
    ])

    # ---- data-driven takeaways -------------------------------------------------------------
    by_grade = segment_rates(df, "loan_grade")
    by_intent = segment_rates(df, "intent_label")
    by_home = segment_rates(df, "home_label")
    g_lo, g_hi = by_grade.iloc[0], by_grade.iloc[-1]
    i_hi, i_lo = by_intent.loc[by_intent["rate"].idxmax()], by_intent.loc[by_intent["rate"].idxmin()]
    h_hi, h_lo = by_home.loc[by_home["rate"].idxmax()], by_home.loc[by_home["rate"].idxmin()]
    ui.insight_row([
        dict(kicker="Grade is the clearest signal", tone="red",
             html=f"Default rate climbs from <b>{g_lo['rate']:.1%}</b> in grade {escape(str(g_lo['loan_grade']))} "
                  f"to <b>{g_hi['rate']:.1%}</b> in grade {escape(str(g_hi['loan_grade']))}."),
        dict(kicker="Purpose matters", tone="amber",
             html=f"<b>{escape(i_hi['intent_label'])}</b> loans default most ({i_hi['rate']:.1%}); "
                  f"<b>{escape(i_lo['intent_label'])}</b> least ({i_lo['rate']:.1%})."),
        dict(kicker="Housing status", tone="indigo",
             html=f"Renters default at <b>{by_home.set_index('home_label').loc['Rent', 'rate']:.1%}</b> versus "
                  f"<b>{h_lo['rate']:.1%}</b> for the lowest group ({escape(h_lo['home_label'])})."
             if h_hi["home_label"] == "Rent" else
             f"<b>{escape(h_hi['home_label'])}</b> borrowers default most ({h_hi['rate']:.1%}); "
             f"<b>{escape(h_lo['home_label'])}</b> least ({h_lo['rate']:.1%})."),
    ])

    # ---- charts ------------------------------------------------------------------------------
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        ui.chart_card(charts.donut_outcome(n_ok, n_def, "Default vs. non-default",
                                           "Class balance of the target variable"), "ov-donut")
    with c2:
        ui.chart_card(charts.rate_bar(by_grade, "loan_grade", n_def / n, "Default rate by loan grade",
                                      "A = best underwriting grade · dashed line = overall rate"), "ov-grade-rate")

    c3, c4 = st.columns(2, gap="medium")
    with c3:
        counts_grade = by_grade[["loan_grade", "loans"]]
        ui.chart_card(charts.count_bar(counts_grade, "loan_grade", "Loan grade distribution",
                                       "Number of loans per grade"), "ov-grade-dist")
    with c4:
        ui.chart_card(charts.count_bar(by_intent[["intent_label", "loans"]], "intent_label",
                                       "Loan purpose distribution", "Number of loans per stated purpose",
                                       horizontal=True), "ov-purpose")

    c5, c6 = st.columns(2, gap="medium")
    inc_cap = 250_000
    above = int((df["person_income"] > inc_cap).sum())
    with c5:
        ui.chart_card(charts.stacked_hist(df, "person_income", 10_000, inc_cap, "Income distribution",
                                          f"Annual income, stacked by outcome · {above:,} loans above $250k not shown"),
                      "ov-income")
    with c6:
        ui.chart_card(charts.stacked_hist(df, "loan_amnt", 1_000, 35_000, "Loan amount distribution",
                                          "Requested loan amount, stacked by outcome"), "ov-amount")

    st.caption("Figures on this page describe the raw CSV (before the notebook's cleaning step). "
               "The Analytics page uses the 32,341 cleaned rows the model was trained on.")
