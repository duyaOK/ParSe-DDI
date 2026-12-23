"""Test scores as fractions. Validation micro-AP is computed separately."""

import numpy as np
from scipy.special import expit
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    cohen_kappa_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)


def score(y, logits, mask=None):
    if not np.isfinite(logits).all():
        raise ValueError("Non-finite logits")
    if mask is None:
        pred = logits.argmax(axis=1)
        return multiclass(y, pred)
    return macro(y, expit(logits), mask)


def multiclass(y, pred):
    return dict(
        ACC=accuracy_score(y, pred),
        Kappa=cohen_kappa_score(y, pred),
        MacroF1=f1_score(y, pred, average="macro", zero_division=0),
    )


def macro(y, prob, mask):
    if mask.shape != prob.shape or not np.isin(mask, [0, 1]).all():
        raise ValueError("Invalid supervision mask")
    acc, curves = [], []
    for j, selected in enumerate(mask.T == 1):
        if not selected.any():
            continue
        t, p = y[selected], prob[selected, j]
        acc.append(accuracy_score(t, p >= 0.5))
        if np.unique(t).size == 2:
            precision, recall, _ = precision_recall_curve(t, p)
            curves.append(
                (
                    roc_auc_score(t, p),
                    auc(recall, precision),
                    average_precision_score(t, p),
                )
            )
    roc, area, ap = np.mean(curves, axis=0) if curves else (np.nan,) * 3
    return dict(
        ACC=np.mean(acc) if acc else np.nan,
        AUC=roc,
        AUPR=area,
        AP=ap,
        ACC_n=len(acc),
        curve_n=len(curves),
    )
