"""Model Performance: metrics from final_metrics.json plus curves recomputed on the held-out set."""
import pandas as pd
import streamlit as st
from sklearn.metrics import average_precision_score, roc_auc_score

from dashboard import charts, ui
from dashboard.config import FINAL_KEY, MODEL_KEYS, NOTEBOOK_FACTS
from dashboard.data import require_metrics
from dashboard.evaluation import (compute_test_eval, confusion_at, derived_confusion,
                                  metrics_at_threshold, threshold_sweep)
from dashboard.model import require_bundle

GLOSSARY = {
    "Accuracy": "Share of all loans classified correctly. Misleading on its own because only ~22% of loans default.",
    "Precision": "Of the applicants the model flags as likely defaulters, how many really defaulted. Low precision means many good applicants are wrongly flagged.",
    "Recall": "Of the loans that really defaulted, how many the model caught. High recall means few missed defaulters.",
    "F1 score": "Harmonic mean of precision and recall; a single number that balances the two.",
    "ROC-AUC": "Probability that a random defaulter gets a higher score than a random repaid loan. 0.5 = chance, 1.0 = perfect ranking. Independent of the threshold.",
    "PR-AUC": "Area under the precision-recall curve (average precision). More informative than ROC-AUC when the positive class is the minority.",
    "Brier score": "Mean squared error of the predicted probabilities. Lower is better; it rewards well-calibrated probabilities, not just good ranking.",
}


def render() -> None:
    metrics = require_metrics()
    bundle = require_bundle()
    final = metrics[FINAL_KEY]
    threshold = float(bundle["threshold"])
    cost_fn, cost_fp = bundle.get("cost_fn", 5), bundle.get("cost_fp", 1)

    ui.page_header(
        "Model performance",
        "How the calibrated XGBoost model performs on the held-out test set, compared with the "
        "logistic-regression baseline and the uncalibrated tuned XGBoost.",
        eyebrow="Evaluation")

    # ---- KPI cards (values straight from final_metrics.json) -------------------------------------
    ui.kpi_grid([
        dict(label="Accuracy", value=f"{final['accuracy']:.2%}", sub="Correct classifications", icon="target", tone="indigo"),
        dict(label="Precision", value=f"{final['precision']:.2%}", sub="Flags that were real defaults", icon="search", tone="blue"),
        dict(label="Recall", value=f"{final['recall']:.2%}", sub="Defaulters caught", icon="shield", tone="teal"),
        dict(label="F1 score", value=f"{final['f1']:.2%}", sub="Precision / recall balance", icon="scale", tone="indigo"),
        dict(label="ROC-AUC", value=f"{final['roc_auc']:.2%}", sub="Ranking quality", icon="trend", tone="teal"),
        dict(label="PR-AUC", value=f"{final['pr_auc']:.2%}", sub="Ranking on the minority class", icon="activity", tone="blue"),
        dict(label="Brier score", value=f"{final['brier']:.4f}", sub="Probability error · lower is better", icon="bar", tone="amber"),
    ])
    st.caption(f"Final model: calibrated XGBoost evaluated at the cost-optimal threshold of {final['threshold']:.2f} "
               f"on 6,469 held-out loans (20% stratified split).")

    # ---- model comparison ------------------------------------------------------------------------
    st.markdown("### Model comparison")
    ui.chart_card(charts.model_comparison(metrics, MODEL_KEYS, "Metrics across the three models",
                                          "Logistic Regression and tuned XGBoost at threshold 0.50; calibrated XGBoost at its cost-optimal threshold"),
                  "pf-compare")

    brier = {MODEL_KEYS[k]: v["brier"] for k, v in metrics.items()}
    cost = {MODEL_KEYS[k]: v["expected_cost"] for k, v in metrics.items()}
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        ui.chart_card(charts.single_metric_bars(brier, "Brier score", "Lower is better · calibration improves it",
                                                ".4f", best=min(brier, key=brier.get)), "pf-brier")
    with c2:
        ui.chart_card(charts.single_metric_bars(cost, f"Expected cost ({cost_fn}×FN + {cost_fp}×FP)",
                                                "Lower is better · the metric the threshold was chosen to minimise",
                                                ",.0f", best=min(cost, key=cost.get)), "pf-cost")
    best_cost = min(cost, key=cost.get)
    st.info(f"**Why accuracy isn't the goal:** tuned XGBoost at 0.50 has higher accuracy "
            f"({metrics['XGBoost tuned (0.5)']['accuracy']:.1%}) but misses more defaulters "
            f"({int(metrics['XGBoost tuned (0.5)']['FN'])} vs. {int(final['FN'])}). With a missed default costing "
            f"{cost_fn}× a wrongly rejected applicant, the calibrated model has the lowest expected cost "
            f"({cost[best_cost]:,.0f} vs. {cost['XGBoost (tuned)']:,.0f} and {cost['Logistic Regression']:,.0f}).",
            icon=":material/lightbulb:")

    with st.expander("Exact values from final_metrics.json"):
        table = pd.DataFrame(metrics).T.rename(index=MODEL_KEYS)
        table = table[["threshold", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier", "FP", "FN", "expected_cost"]]
        table.columns = ["Threshold", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "Brier", "FP", "FN", "Expected cost"]
        st.dataframe(table.style.format({
            "Threshold": "{:.2f}", "Accuracy": "{:.4f}", "Precision": "{:.4f}", "Recall": "{:.4f}", "F1": "{:.4f}",
            "ROC-AUC": "{:.4f}", "PR-AUC": "{:.4f}", "Brier": "{:.4f}", "FP": "{:.0f}", "FN": "{:.0f}",
            "Expected cost": "{:,.0f}"}), width="stretch")

    # ---- held-out evaluation ---------------------------------------------------------------------
    ev = compute_test_eval(bundle, metrics)
    n_pos = int(ev.y.sum())
    n_neg = int(len(ev.y) - n_pos)
    if not ev.verified:
        n_pos, n_neg = NOTEBOOK_FACTS["test_support"]["defaulted"], NOTEBOOK_FACTS["test_support"]["repaid"]

    st.markdown("### Confusion matrix")
    names = {v: k for k, v in MODEL_KEYS.items()}
    choice = st.segmented_control("Model", list(MODEL_KEYS.values()), default=MODEL_KEYS[FINAL_KEY],
                                  key="cm_model", label_visibility="collapsed")
    choice = choice or MODEL_KEYS[FINAL_KEY]
    row = metrics[names[choice]]
    cm = derived_confusion(row, n_pos, n_neg)
    cc1, cc2 = st.columns([3, 2], gap="medium")
    with cc1:
        ui.chart_card(charts.confusion_heatmap(
            cm, f"{choice}: confusion matrix", f"Held-out test set · threshold {row['threshold']:.2f}"), "pf-cm")
    with cc2:
        with ui.card("cm-read"):
            st.markdown("##### Reading the matrix")
            st.markdown(
                f"- **{cm['tp']:,}** defaulters correctly flagged (recall {cm['tp'] / (cm['tp'] + cm['fn']):.1%})\n"
                f"- **{cm['fn']:,}** defaulters missed: each costs **{cost_fn}×** in the cost model\n"
                f"- **{cm['fp']:,}** good applicants wrongly flagged: each costs **{cost_fp}×**\n"
                f"- **{cm['tn']:,}** good applicants correctly cleared")
            st.caption("Counts are exact: false positives and false negatives come from `final_metrics.json`, "
                       "and the other two cells follow from the test-set class totals "
                       f"({n_neg:,} repaid / {n_pos:,} defaulted).")

    st.markdown("### ROC, precision-recall and calibration")
    if not ev.verified:
        st.warning("The held-out test set could not be reproduced to match `final_metrics.json` in this "
                   "environment (different data or library versions?), so the curves are hidden rather than shown "
                   f"with possibly wrong numbers. {ev.detail}")
        st.stop()

    op = dict(confusion_at(ev.y, ev.proba, threshold), threshold=threshold)
    auc = float(roc_auc_score(ev.y, ev.proba))
    ap = float(average_precision_score(ev.y, ev.proba))
    r1, r2 = st.columns(2, gap="medium")
    with r1:
        ui.chart_card(charts.roc_curve_fig(ev.y, ev.proba, op, auc, "ROC curve",
                                           "Calibrated XGBoost · star = chosen operating point"), "pf-roc")
    with r2:
        ui.chart_card(charts.pr_curve_fig(ev.y, ev.proba, op, ap, "Precision-recall curve",
                                          "Calibrated XGBoost · star = chosen operating point"), "pf-pr")
    st.caption("Curves are recomputed by scoring the held-out test rows with the saved model. The test split is "
               "rebuilt from the CSV with the notebook's cleaning rules and `random_state=42`, and was checked "
               f"against `final_metrics.json` ({ev.detail}). Curves for the other two models are not shown because "
               "their fitted pipelines are not stored in the model bundle.")

    k1, k2 = st.columns([1, 1], gap="medium")
    with k1:
        ui.chart_card(charts.calibration_fig(ev.y, ev.proba, "Calibration (reliability) curve",
                                             "Predicted probability vs. observed default rate, 10 bins"), "pf-cal")
    with k2:
        with ui.card("cal-read"):
            st.markdown("##### Why calibrate?")
            st.markdown(
                "Raw XGBoost scores rank applicants well but are not true probabilities, especially with "
                "class weighting. Sigmoid calibration maps them to values that can be read as risk: when the "
                f"model says 30%, about 30% of such loans default. Test Brier score improved from "
                f"**{metrics['XGBoost tuned (0.5)']['brier']:.4f}** (tuned XGBoost) to **{final['brier']:.4f}** "
                "(calibrated). Points close to the diagonal mean well-calibrated probabilities.")

    # ---- threshold -------------------------------------------------------------------------------
    st.markdown("### Decision threshold")
    with ui.card("threshold-text"):
        st.markdown(
            f"The app flags an applicant when the calibrated default probability is **≥ {threshold:.0%}**, far below "
            f"the naive 50%. The threshold was chosen by minimising expected cost on out-of-fold training "
            f"predictions, assuming a missed default costs **{cost_fn}×** a wrongly rejected applicant. For "
            f"comparison, maximising F1 would have chosen **{NOTEBOOK_FACTS['f1_optimal_threshold']:.3f}**, "
            f"which catches far fewer defaulters. A lower threshold buys recall at the price of precision; "
            "the explorer below shows that trade-off on the test set.")

    sweep = threshold_sweep(ev.y, ev.proba, cost_fn, cost_fp)
    t1, t2 = st.columns(2, gap="medium")
    with t1:
        ui.chart_card(charts.threshold_cost_fig(sweep, threshold, f"Expected cost ({cost_fn}×FN + {cost_fp}×FP)",
                                                "Expected cost vs. threshold",
                                                "Diagnostic on the test set; the threshold itself was fixed on training data"), "pf-tcost")
    with t2:
        ui.chart_card(charts.threshold_tradeoff_fig(sweep, threshold, "Precision / recall trade-off",
                                                    "Raising the threshold gains precision and loses recall"), "pf-ttrade")

    with ui.card("explorer"):
        st.markdown("##### Threshold explorer")
        t = st.slider("Decision threshold", 0.02, 0.98, threshold, 0.01, key="explore_threshold",
                      help="Move the threshold to see how test-set outcomes change.")
        m = metrics_at_threshold(ev.y, ev.proba, t, cost_fn, cost_fp)
        ui.kpi_grid([
            dict(label="Recall", value=f"{m['recall']:.1%}", sub=f"{m['tp']:,} caught · {m['fn']:,} missed", icon="shield", tone="teal"),
            dict(label="Precision", value=f"{m['precision']:.1%}", sub=f"{m['fp']:,} wrongly flagged", icon="search", tone="blue"),
            dict(label="Accuracy", value=f"{m['accuracy']:.1%}", sub="Overall correct", icon="target", tone="indigo"),
            dict(label="Expected cost", value=f"{m['cost']:,.0f}", sub=f"{cost_fn}×FN + {cost_fp}×FP", icon="dollar", tone="amber"),
        ])

    # ---- glossary --------------------------------------------------------------------------------
    st.markdown("### Metric glossary")
    cols = st.columns(2, gap="medium")
    for i, (name, text) in enumerate(GLOSSARY.items()):
        with cols[i % 2]:
            with st.expander(name):
                st.write(text)
