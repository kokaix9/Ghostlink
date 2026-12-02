"""Evaluation metrics for the (rare) illicit class."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)


def best_threshold(y_true: np.ndarray, prob: np.ndarray) -> float:
    """Decision threshold that maximises illicit-class F1 (chosen on validation only)."""
    p, r, t = precision_recall_curve(y_true, prob)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    i = int(np.nanargmax(f1[:-1]))
    return float(t[i])


def evaluate(y_true: np.ndarray, prob: np.ndarray, threshold: float) -> dict:
    pred = (prob >= threshold).astype(int)
    return {
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "auprc": average_precision_score(y_true, prob),
        "auroc": roc_auc_score(y_true, prob),
        "threshold": threshold,
    }


def per_timestep_f1(y_true, prob, threshold, timesteps) -> dict[int, float]:
    out = {}
    for t in np.unique(timesteps):
        m = timesteps == t
        out[int(t)] = f1_score(y_true[m], (prob[m] >= threshold).astype(int), zero_division=0)
    return out
