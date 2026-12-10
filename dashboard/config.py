"""Static configuration: file locations, labels and facts documented in the training notebook."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUNDLE_PATH = ROOT / "credit_risk_bundle.joblib"
DATA_PATH = ROOT / "dataset/credit_risk_dataset.csv"
METRICS_PATH = ROOT / "final_metrics.json"
LOGO_PATH = ROOT / "assets" / "logo.svg"

APP_NAME = "CreditLens"

# Split used in Credit_Risk_Final.ipynb (cell 26). Needed to rebuild the held-out test set.
TEST_SIZE = 0.20
RANDOM_STATE = 42

GRADE_ORDER = list("ABCDEFG")
INTENT_LABELS = {
    "EDUCATION": "Education", "MEDICAL": "Medical", "VENTURE": "Venture",
    "PERSONAL": "Personal", "DEBTCONSOLIDATION": "Debt consolidation",
    "HOMEIMPROVEMENT": "Home improvement",
}
HOME_LABELS = {"RENT": "Rent", "MORTGAGE": "Mortgage", "OWN": "Own", "OTHER": "Other"}

MODEL_KEYS = {
    "Logistic Regression (0.5)": "Logistic Regression",
    "XGBoost tuned (0.5)": "XGBoost (tuned)",
    "FINAL: calibrated XGBoost": "Calibrated XGBoost",
}
FINAL_KEY = "FINAL: calibrated XGBoost"

# Numbers printed by the notebook that are not stored in the bundle or the metrics JSON.
# Each one is annotated with the notebook cell that produced it.
NOTEBOOK_FACTS = {
    "f1_optimal_threshold": 0.608,          # cell 40
    "cost_optimal_threshold": 0.130,        # cell 40
    "cv_folds": 5,                          # cell 2 (N_FOLDS)
    "search_iterations": 100,               # cell 2 (N_ITER)
    "ablation_full_roc_auc": 0.9475,        # cell 60
    "ablation_no_grade_rate_roc_auc": 0.8965,
    "ablation_full_pr_auc": 0.9029,
    "ablation_no_grade_rate_pr_auc": 0.8080,
    # Held-out class counts from the cell-43 classification report. The Performance page re-derives
    # them from the reproduced split and only falls back to these if that check cannot run.
    "test_support": {"repaid": 5065, "defaulted": 1404},
    # 5-fold CV on the training split, cell 32 (mean values)
    "cv_baselines": {
        "Logistic Regression": {"roc_auc": 0.881, "pr_auc": 0.729},
        "Random Forest": {"roc_auc": 0.931, "pr_auc": 0.881},
        "XGBoost (default)": {"roc_auc": 0.946, "pr_auc": 0.900},
    },
    "brier_oof_train": {"uncalibrated": 0.0605, "calibrated": 0.0545},   # cell 38
}

FEATURE_LABELS = {
    "person_age": "Age", "person_income": "Income", "person_emp_length": "Employment length",
    "loan_amnt": "Loan amount", "loan_int_rate": "Interest rate",
    "loan_percent_income": "Loan-to-income ratio", "cb_person_cred_hist_length": "Credit history length",
    "log_income": "Income (log scale)", "income_per_cred_year": "Income per credit-history year",
    "int_rate_x_lti": "Interest rate × loan-to-income",
}
