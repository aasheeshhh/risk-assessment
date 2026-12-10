# CreditLens: Credit Risk Analytics Dashboard

Multi-page Streamlit dashboard around a calibrated XGBoost credit-default model.
Educational portfolio project, **not** a real lending decision system.

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Structure
```
app.py                      entry point: page config, CSS, sidebar navigation
credit_features.py          add_features() (unchanged, shared with the notebook)
credit_risk_bundle.joblib   trained model + threshold + feature_cols (unchanged)
credit_risk_dataset.csv     32,581-row dataset
final_metrics.json          evaluation metrics (unchanged)
requirements.txt
.streamlit/config.toml      light + dark theme definitions
assets/logo.svg
dashboard/
  config.py                 paths, labels, facts quoted from the notebook
  theme.py                  colour tokens, light/dark detection
  data.py                   cached loading, the notebook's cleaning rules, aggregations
  model.py                  bundle loading, predict(), explain(), presets (ML logic lives here)
  evaluation.py             reproduces the held-out test set and verifies it against the JSON
  charts.py                 all Plotly figures (single styling function)
  ui.py                     CSS, KPI cards, headers, sidebar brand
views/
  overview.py  prediction.py  analytics.py  performance.py  about.py
```

## ML integrity
* `predict()` runs the original pipeline: raw row -> `add_features()` -> `bundle["feature_cols"]` order -> `predict_proba()`.
* Threshold always comes from `bundle["threshold"]`.
* `explain()` and `pretty_name()` are the original functions.
* Metrics shown are read from `final_metrics.json`. Confusion matrices follow from its FP/FN plus test class counts.
* ROC/PR/calibration curves are computed by scoring the reproduced test split (notebook cleaning + `random_state=42`)
  with the saved model; the app checks the result against the JSON and hides the curves if it does not match.
