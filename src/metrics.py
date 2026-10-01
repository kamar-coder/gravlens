"""Metrics for imbalanced binary classification (lensing is a rare signal).

Accuracy is intentionally NOT reported: with ~1 lens per 10^4 galaxies a
model that always says "no lens" is ~100% accurate and 0% useful.
"""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve


def recall_at_fpr(y, p, fpr_caps=(0.001, 0.01, 0.1)):
    """TPR at fixed false-positive-rate caps (the field's practical metric)."""
    fpr, tpr, _ = roc_curve(y, p)
    out = {}
    for cap in fpr_caps:
        idx = min(int(np.searchsorted(fpr, cap)), len(tpr) - 1)
        out[f"recall@{cap}"] = float(tpr[idx])
    return out


def compute_metrics(y, p):
    y = np.asarray(y, dtype=np.int64).ravel()
    p = np.asarray(p, dtype=np.float32).ravel()
    if len(np.unique(y)) < 2:
        return {"roc_auc": float("nan"), "pr_auc": float("nan"),
                "n": int(len(y)), "n_pos": int(y.sum()), "n_neg": int((1 - y).sum())}
    m = {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "n": int(len(y)),
        "n_pos": int(y.sum()),
        "n_neg": int((1 - y).sum()),
    }
    m.update(recall_at_fpr(y, p))
    return m
