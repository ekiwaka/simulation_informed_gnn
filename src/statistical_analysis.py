"""6. Resample whole subjects with common multiplicities for every predictor."""

import numpy as np
import pandas as pd
from .metrics import dice, NAMES, score


def counts(n, cfg):
    return np.random.default_rng(cfg["bootstrap_seed"]).multinomial(
        n, np.full(n, 1 / n), size=cfg["draws"]
    )


def draws(y, p, multiplicity):
    """Group score ties, then integrate each resampled empirical PR and ROC curve."""
    order = np.argsort(-p.ravel(), kind="stable")
    end = np.flatnonzero(np.r_[np.diff(p.ravel()[order]) != 0, True])
    labels = y.ravel()[order]
    subject = order // p.shape[1]
    result = []
    for block in np.array_split(multiplicity, max(1, len(multiplicity) // 100)):
        weight = block[:, subject]
        tp = (labels * weight).cumsum(1)[:, end]
        total = weight.cumsum(1)[:, end]
        fp = total - tp
        recall = tp / tp[:, [-1]]
        precision = tp / np.maximum(total, 1)
        ap = (precision * np.diff(recall, axis=1, prepend=0)).sum(1)
        fpr = fp / fp[:, [-1]]
        roc = (
            (recall + np.column_stack([np.zeros(len(block)), recall[:, :-1]]))
            * 0.5
            * np.diff(fpr, axis=1, prepend=0)
        ).sum(1)
        result.append(np.column_stack([ap, roc, block @ dice(y, p) / block.sum(1)]))
    return np.vstack(result)


def comparison(y, predictions, pairs, cfg):
    mult = counts(len(y), cfg)
    boot = {name: draws(y, p, mult) for name, p in predictions.items()}
    point = {name: score(y, p) for name, p in predictions.items()}
    rows = []
    for left, right in pairs:
        low, high = np.quantile(boot[left] - boot[right], [0.025, 0.975], axis=0)
        for j, key in enumerate(NAMES):
            rows.append(
                dict(
                    left=left,
                    right=right,
                    metric=key,
                    prevalence=y.mean(),
                    delta=point[left][key] - point[right][key],
                    low=low[j],
                    high=high[j],
                )
            )
    return pd.DataFrame(rows)
