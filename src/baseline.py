"""2. Regularised independent-node logistic regression."""

from sklearn.linear_model import LogisticRegression
import numpy as np
from .metrics import ap


def rows(x):
    return x.reshape(-1, x.shape[-1])


def tune(train, valid, scale, cfg):
    x, v = map(lambda d: rows(scale.transform(d)), (train, valid))
    grid = []
    best = -1
    for c in cfg["logistic_C"]:
        for weight in cfg["logistic_weights"]:
            model = LogisticRegression(
                C=c, class_weight={0: 1, 1: weight}, max_iter=1000, tol=1e-8
            )
            model.fit(x, train.y.ravel())
            value = ap(valid.y, model.predict_proba(v)[:, 1])
            grid.append(dict(C=c, weight=weight, ap=value, prevalence=valid.y.mean()))
            if value > best:
                best = value
                chosen = model
    return chosen, grid


def predict(model, scale, data):
    x = scale.transform(data)
    return model.predict_proba(rows(x))[:, 1].reshape(x.shape[:2])
