"""Dataset loading, the notebook's cleaning rules, and analytics helpers."""
import json

import numpy as np
import pandas as pd
import streamlit as st

from .config import DATA_PATH, GRADE_ORDER, HOME_LABELS, INTENT_LABELS, METRICS_PATH

MIN_SEGMENT = 30  # segments smaller than this are drawn faded / masked as unreliable


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading dataset…")
def load_raw() -> pd.DataFrame:
    """The 32,581-row CSV exactly as supplied."""
    return pd.read_csv(DATA_PATH)


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Re-implementation of the notebook's cleaning cell (cell 20) so analytics use the same rows
    the model was trained on. Returns the cleaned frame and the step-by-step log."""
    d = df.copy()
    log = [("Original rows", len(d))]

    def step(label):
        log.append((label, len(d)))

    d = d.drop_duplicates()
    step("Remove duplicate rows")
    d = d[d["person_age"].between(18, 100)]
    step("Age between 18 and 100")
    emp = d["person_emp_length"]
    d = d[emp.isna() | ((emp <= 60) & (emp <= d["person_age"] - 14))]
    step("Employment length plausible")
    d = d[(d["person_income"] > 0) & (d["loan_amnt"] > 0)]
    step("Income and loan amount > 0")
    rate = d["loan_int_rate"]
    d = d[rate.isna() | rate.between(0, 40)]
    step("Interest rate within 0–40%")
    implied = d["loan_amnt"] / d["person_income"]
    d = d[~((implied - d["loan_percent_income"]).abs() > 0.05)]
    step("Loan-to-income consistent")

    log_df = pd.DataFrame(log, columns=["Step", "Rows remaining"])
    log_df["Removed"] = (-log_df["Rows remaining"].diff()).fillna(0).astype(int)
    return d.reset_index(drop=True), log_df


def add_analytics_columns(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["outcome"] = np.where(d["loan_status"] == 1, "Defaulted", "Repaid")
    d["age_group"] = pd.cut(
        d["person_age"], [17, 22, 25, 28, 32, 40, 100],
        labels=["18–22", "23–25", "26–28", "29–32", "33–40", "41+"])
    d["income_group"] = pd.cut(
        d["person_income"], [0, 25_000, 40_000, 55_000, 75_000, 100_000, 150_000, np.inf],
        labels=["<$25k", "$25–40k", "$40–55k", "$55–75k", "$75–100k", "$100–150k", "$150k+"])
    d["lti_band"] = pd.cut(
        d["loan_percent_income"], [-0.01, 0.1, 0.2, 0.3, 0.5, np.inf],
        labels=["<10%", "10–20%", "20–30%", "30–50%", ">50%"])
    d["rate_band"] = pd.cut(
        d["loan_int_rate"], [0, 7, 9, 11, 13, 15, 17, 19, 100],
        labels=["<7%", "7–9%", "9–11%", "11–13%", "13–15%", "15–17%", "17–19%", "19%+"])
    d["intent_label"] = d["loan_intent"].map(INTENT_LABELS)
    d["home_label"] = d["person_home_ownership"].map(HOME_LABELS)
    d["loan_grade"] = pd.Categorical(d["loan_grade"], categories=GRADE_ORDER, ordered=True)
    return d


@st.cache_data(show_spinner="Preparing analytics…")
def load_clean() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cleaned dataset (same rows as model training) with analytics columns, plus cleaning log."""
    cleaned, log = clean_dataset(load_raw())
    return add_analytics_columns(cleaned), log


@st.cache_data(show_spinner=False)
def load_raw_enriched() -> pd.DataFrame:
    """Raw 32,581 rows plus the derived label columns (used by the Overview page)."""
    return add_analytics_columns(load_raw())


@st.cache_data
def load_metrics() -> dict:
    with open(METRICS_PATH, encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------------
# Graceful failure helpers (used by every page)
# ----------------------------------------------------------------------------
def require_raw() -> pd.DataFrame:
    try:
        return load_raw_enriched()
    except FileNotFoundError:
        st.error(f"`{DATA_PATH.name}` was not found."
                 "Please ensure the dataset exists at dataset/credit_risk_dataset.csv and reload the application.")
        st.stop()
    except Exception as exc:  # corrupt / unreadable CSV
        st.error(f"Could not read `{DATA_PATH.name}`: {exc}")
        st.stop()


def require_clean() -> tuple[pd.DataFrame, pd.DataFrame]:
    require_raw()
    return load_clean()


def require_metrics() -> dict:
    try:
        return load_metrics()
    except FileNotFoundError:
        st.error(f"`{METRICS_PATH.name}` was not found. Place it next to `app.py` and reload.")
        st.stop()
    except Exception as exc:
        st.error(f"Could not read `{METRICS_PATH.name}`: {exc}")
        st.stop()


# ----------------------------------------------------------------------------
# Aggregations
# ----------------------------------------------------------------------------
def segment_rates(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Loans, defaults and default rate per value of `col` (categorical order is preserved)."""
    g = df.groupby(col, observed=True)["loan_status"].agg(loans="size", defaults="sum").reset_index()
    g["rate"] = g["defaults"] / g["loans"]
    return g


def default_rate(df: pd.DataFrame) -> float:
    return float(df["loan_status"].mean()) if len(df) else float("nan")
