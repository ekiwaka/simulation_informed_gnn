"""5. Compare independent scores within subjects before combining them."""

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from .metrics import ranks


def logits(p):
    return logit(np.clip(p, 1e-6, 1 - 1e-6))


def calibrator(p, y):
    return LogisticRegression(C=1.0, tol=1e-8).fit(logits(p).reshape(-1, 1), y.ravel())


def calibrated(model, p):
    return model.predict_proba(logits(p).reshape(-1, 1))[:, 1].reshape(p.shape)


def agreement(data, ml, k):
    sim = data.sim
    top = ((ranks(ml) <= k) & (ranks(sim) <= k)).sum(1) / k
    rho = [spearmanr(a, b).statistic for a, b in zip(sim, ml)]
    return pd.DataFrame(
        dict(
            subject_id=data.ids,
            rho=rho,
            overlap=top,
            disagreement=1 - top,
            confidence=data.confidence,
            available=data.available.astype(int),
            missing=np.isnan(data.a).mean((1, 2)),
            density=(data.graph > 0).sum((1, 2))
            / (data.graph.shape[1] * (data.graph.shape[1] - 1)),
            strength=data.graph.sum(2).mean(1),
        )
    )


def fuse(data, raw, calibration, weight, cutoff):
    ml = calibrated(calibration["real"], raw["real"])
    sim = calibrated(calibration["simulation"], data.sim)
    share = weight * (data.confidence[:, None] > cutoff)
    return {
        **raw,
        "simulation": data.sim[None],
        "average": (ml + sim) / 2,
        "informed": (1 - share) * ml + share * sim,
    }
