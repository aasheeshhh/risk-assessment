import numpy as np
import pandas as pd


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise engineered features, shared by training and the app."""
    out = df.copy()
    out["log_income"] = np.log1p(out["person_income"])
    out["income_per_cred_year"] = out["person_income"] / out["cb_person_cred_hist_length"].clip(lower=1)
    out["int_rate_x_lti"] = out["loan_int_rate"] * out["loan_percent_income"]
    return out
