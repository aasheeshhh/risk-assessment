# CreditLens – Credit Risk Assessment & Analytics System

An end-to-end Machine Learning application that predicts loan default risk using a calibrated XGBoost model. CreditLens combines cost-sensitive classification, explainable predictions, and interactive financial analytics in a multi-page Streamlit dashboard.

## Overview

CreditLens is a machine learning project designed to assess the likelihood of loan default based on applicant and loan-related information.

The system goes beyond basic binary classification by incorporating probability calibration and cost-sensitive decision-making to produce more meaningful risk assessments.

It also provides an interactive dashboard where users can explore historical loan data, analyze default patterns, evaluate model performance, and understand individual predictions.

**This is an educational portfolio project, not a production lending or financial decision system.**

## Key Features

- **Credit Risk Prediction:** Estimates the probability of loan default using a calibrated XGBoost classifier.
- **Three-Level Risk Classification:** Categorizes applicants into Low Risk, Borderline Risk, and High Risk.
- **Explainable Predictions:** Displays individual feature contributions to help understand model predictions.
- **Cost-Sensitive Classification:** Uses a decision threshold optimized around the relative costs of false negatives and false positives.
- **Interactive Analytics:** Explore loan distributions, default rates, applicant segments, and risk factors.
- **Model Comparison:** Evaluates Logistic Regression, tuned XGBoost, and calibrated XGBoost.
- **Model Performance Dashboard:** Visualizes confusion matrices, ROC curves, Precision-Recall curves, calibration curves, and threshold trade-offs.
- **Interactive Interface:** Multi-page Streamlit application with Plotly visualizations.

## Machine Learning Workflow

The project follows an end-to-end machine learning workflow:

1. **Data Understanding & Cleaning**
   - Explore the dataset and identify missing values.
   - Remove duplicate records.
   - Handle invalid and implausible values.
   - Validate loan-to-income consistency.

2. **Feature Engineering**

   Three additional features are created:

   | Feature | Description |
   |---|---|
   | `log_income` | Log-transformed applicant income |
   | `income_per_cred_year` | Income relative to credit history length |
   | `int_rate_x_lti` | Interest rate multiplied by loan-to-income ratio |

3. **Preprocessing**
   - Numerical missing-value imputation.
   - Missing-value indicators.
   - One-hot encoding for categorical variables.

4. **Model Training & Comparison**
   - Logistic Regression baseline.
   - Random Forest baseline.
   - XGBoost baseline.
   - Hyperparameter tuning using RandomizedSearchCV.

5. **Probability Calibration**
   - Apply sigmoid calibration using `CalibratedClassifierCV`.
   - Improve the reliability of predicted default probabilities.

6. **Threshold Optimization**
   - Evaluate different decision thresholds.
   - Incorporate asymmetric misclassification costs.
   - Select the threshold that minimizes expected classification cost.

7. **Model Evaluation & Deployment**
   - Evaluate the final model on a held-out test set.
   - Save the trained model using Joblib.
   - Integrate the model into a Streamlit application.

## Model Performance

The final calibrated XGBoost model achieved the following results on the held-out test dataset:

| Metric | Score |
|---|---:|
| Accuracy | 87.34% |
| Precision | 65.68% |
| Recall | 87.25% |
| F1 Score | 74.95% |
| ROC-AUC | 95.09% |
| PR-AUC | 90.72% |
| Brier Score | 0.0532 |

### Why Probability Calibration and Threshold Optimization?

Rather than relying on the conventional 0.50 classification threshold, CreditLens uses a cost-sensitive threshold of **0.13**.

The threshold is selected using out-of-fold training predictions, assuming that missing a loan defaulter costs five times more than incorrectly flagging an applicant who would have repaid.

This approach prioritizes identifying potential defaulters while explicitly considering the trade-off between precision and recall.

## Application Pages

The Streamlit application contains five main sections:

| Page | Description |
|---|---|
| Overview | Portfolio statistics, loan distributions, and default patterns |
| Risk Prediction | Interactive applicant inputs, risk assessment, and prediction explanations |
| Data Analytics | Filterable analysis of default rates and risk factors |
| Model Performance | Model comparison, evaluation metrics, ROC, PR, calibration, and threshold analysis |
| About | Dataset information, methodology, feature engineering, and limitations |

## Tech Stack

**Programming Language**
- Python

**Machine Learning & Data Processing**
- Scikit-learn
- XGBoost
- Pandas
- NumPy

**Visualization**
- Plotly

**Application Development**
- Streamlit

**Model Persistence**
- Joblib

**Development Environment**
- Jupyter Notebook

## Project Structure

```text
risk-assessment/
│
├── app.py
├── credit_features.py
├── credit_risk.ipynb
├── credit_risk_bundle.joblib
├── final_metrics.json
├── requirements.txt
│
├── dataset/
│   └── credit_risk_dataset.csv
│
├── dashboard/
│   ├── config.py
│   ├── charts.py
│   ├── data.py
│   ├── evaluation.py
│   ├── model.py
│   ├── theme.py
│   └── ui.py
│
├── views/
│   ├── overview.py
│   ├── prediction.py
│   ├── analytics.py
│   ├── performance.py
│   └── about.py
│
├── assets/
│   └── logo.svg
│
└── .streamlit/
    └── config.toml
```

## Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/aasheeshhh/risk-assessment.git

cd risk-assessment
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**
```bash
.venv\Scripts\activate
```

**Linux / macOS:**
```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the dataset

Place the dataset at:

```text
dataset/credit_risk_dataset.csv
```

The project dataset is included in this repository:
dataset/credit_risk_dataset.csv

The application loads the dataset directly from this location for data analysis, visualizations, and model evaluation.No separate dataset download is required.

### 5. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## Model Artifacts

The repository includes:

- `credit_risk_bundle.joblib` – Trained calibrated XGBoost model, decision threshold, and feature column information.
- `final_metrics.json` – Evaluation metrics for the compared models.
- `credit_features.py` – Shared feature engineering logic used during training and prediction.

## Limitations & Responsible Use

- This project uses a public dataset that is likely simulated and may not represent real-world lending populations.
- Age is included as a model feature, which raises fairness and regulatory concerns in actual lending decisions.
- Loan grade and interest rate are underwriting-related variables that may already encode prior lending decisions.
- The cost ratio used for threshold optimization is an assumption, not a validated business cost model.
- Evaluation uses a random train/test split rather than temporal validation.
- No formal fairness audit, regulatory compliance assessment, or human lending review workflow has been implemented.

**CreditLens is intended for educational and demonstration purposes only. Predictions must not be used to approve or reject real loan applicants.**

## Author

**Aasheesh Ligade**

GitHub: [@aasheeshhh](https://github.com/aasheeshhh)

---

If you found this project interesting, consider giving the repository a star!