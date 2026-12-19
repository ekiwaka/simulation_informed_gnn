"""6. Pooled average precision and ROC area, subject-macro Dice."""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

NAMES = ["ap", "auroc", "dice"]


def ap(y, p):
    return float(average_precision_score(y.ravel(), p.ravel()))


def ranks(p):
    # Arrays are in ascending node ID order before the stable sort.
    return np.argsort(np.argsort(-p, axis=1, kind="stable"), axis=1) + 1


def hits(y, p):
    return ranks(p) <= y.sum(1, keepdims=True)


def dice(y, p):
    return (hits(y, p) * y).sum(1) / y.sum(1)


def score(y, p):
    if y.shape != p.shape or y.ndim != 2 or not np.isfinite(p).all():
        raise ValueError("Invalid prediction array")
    return dict(
        prevalence=y.mean(),
        ap=ap(y, p),
        auroc=roc_auc_score(y.ravel(), p.ravel()),
        dice=dice(y, p).mean(),
    )
