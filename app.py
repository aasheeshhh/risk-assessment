"""CreditLens: credit risk analytics dashboard.

Run:  streamlit run app.py
Needs (in this folder): credit_risk_bundle.joblib, credit_features.py, credit_risk_dataset.csv,
final_metrics.json. The bundle and metrics come from running Credit_Risk_Final.ipynb.
"""
import streamlit as st

from dashboard import ui
from dashboard.config import APP_NAME
from dashboard.model import load_bundle
from views import about, analytics, overview, performance, prediction

st.set_page_config(page_title=f"{APP_NAME} · Credit Risk Analytics", page_icon=":material/query_stats:",
                   layout="wide", initial_sidebar_state="auto")
ui.inject_css()

pages = [
    st.Page(overview.render, title="Overview", icon=":material/space_dashboard:", url_path="overview", default=True),
    st.Page(prediction.render, title="Risk Prediction", icon=":material/speed:", url_path="prediction"),
    st.Page(analytics.render, title="Data Analytics", icon=":material/insights:", url_path="analytics"),
    st.Page(performance.render, title="Model Performance", icon=":material/model_training:", url_path="performance"),
    st.Page(about.render, title="About", icon=":material/info:", url_path="about"),
]
navigation = st.navigation(pages, position="sidebar")

try:
    _bundle = load_bundle()
except Exception:  # pages show a detailed message; the sidebar simply omits the model card
    _bundle = None
ui.sidebar_brand_and_footer(_bundle)

navigation.run()
