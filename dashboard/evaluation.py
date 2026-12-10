"""Held-out evaluation data for the Model Performance page.

The bundle does not store test predictions, so they are reproduced rather than invented: the
notebook's cleaning rules and its `train_test_split(test_size=0.2, random_state=42, stratify=y)` are
re-applied to the supplied CSV and the *saved* model scores the resulting test rows. The result is
then checked against `final_metrics.json` (confusion counts and ROC-AUC). If the check fails the page
hides the curves instead of showing numbers that might be wrong.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split

from credit_features import add_features

from .config import FINAL_KEY, RANDOM_STATE, TEST_SIZE
from .data import clean_dataset, load_raw


@dataclass
class TestEval:
    y: np.ndarray
    proba: np.ndarray
    verified: bool
    detail: str


def confusion_at(y: np.ndarray, proba: np.ndarray, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


@st.cache_data(show_spinner="Scoring the held-out test set…")
def compute_test_eval(_bundle: dict, metrics: dict) -> TestEval:
    clean, _ = clean_dataset(load_raw())
    feats = add_features(clean)
    X = feats[_bundle["feature_cols"]]
    y = feats["loan_status"]
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)

    proba = _bundle["model"].predict_proba(X_test)[:, 1]
    y_arr = np.asarray(y_test)

    ref = metrics[FINAL_KEY]
    thr = float(_bundle["threshold"])
    c = confusion_at(y_arr, proba, thr)
    auc = float(roc_auc_score(y_arr, proba))
    ok = (c["fp"] == int(ref["FP"]) and c["fn"] == int(ref["FN"])
          and abs(auc - ref["roc_auc"]) < 1e-4)
    detail = (f"Recomputed FP={c['fp']}, FN={c['fn']}, ROC-AUC={auc:.4f} "
              f"vs. JSON FP={int(ref['FP'])}, FN={int(ref['FN'])}, ROC-AUC={ref['roc_auc']:.4f}")
    return TestEval(y=y_arr, proba=proba, verified=ok, detail=detail)


def derived_confusion(metrics_row: dict, n_pos: int, n_neg: int) -> dict:
    """Full 2x2 table from the JSON's FP/FN plus the test-set class counts (exact arithmetic)."""
    fp, fn = int(metrics_row["FP"]), int(metrics_row["FN"])
    return dict(tn=n_neg - fp, fp=fp, fn=fn, tp=n_pos - fn)


def metrics_at_threshold(y: np.ndarray, proba: np.ndarray, threshold: float, cost_fn: float, cost_fp: float) -> dict:
    c = confusion_at(y, proba, threshold)
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    total = tp + fp + fn + tn
    return dict(
        **c,
        accuracy=(tp + tn) / total,
        precision=tp / (tp + fp) if tp + fp else float("nan"),
        recall=tp / (tp + fn) if tp + fn else float("nan"),
        cost=cost_fn * fn + cost_fp * fp,
    )


def threshold_sweep(y: np.ndarray, proba: np.ndarray, cost_fn: float, cost_fp: float) -> pd.DataFrame:
    rows = []
    for t in np.linspace(0.02, 0.98, 97):
        m = metrics_at_threshold(y, proba, float(t), cost_fn, cost_fp)
        p, r = m["precision"], m["recall"]
        f1 = 2 * p * r / (p + r) if p and r and (p + r) else float("nan")
        rows.append(dict(threshold=float(t), precision=p, recall=r, f1=f1, cost=m["cost"]))
    return pd.DataFrame(rows)
