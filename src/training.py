"""3 / 4. Full-batch Adam, inverted dropout and validation stopping."""

from dataclasses import dataclass
import numpy as np
from scipy.special import expit
from . import gnn
from .graph_ablations import operator
from .metrics import ap


@dataclass
class Network:
    params: list
    seed: int
    kind: str
    mode: str
    depth: int
    epoch: int
    val_ap: float
    prior: float

    def predict(self, data, scale):
        p = operator(data.graph, self.kind, self.seed, self.depth)
        x = scale.transform(data, self.mode)
        result = expit(gnn.forward(self.params, x, p)[0])
        if self.mode == "B":
            result[~data.available] = self.prior
        return result


def train_one(
    train, valid, scale, settings, seed, kind="real", mode="AB", augment=None
):
    rng = np.random.default_rng(seed)
    width = settings["width"]
    depth = settings["depth"]
    x = scale.transform(train, mode)
    xv = scale.transform(valid, mode)
    p = operator(train.graph, kind, seed, depth)
    pv = operator(valid.graph, kind, seed, depth)
    params = gnn.initialize(x.shape[-1], width, rng)
    first, second = ([np.zeros_like(w) for w in params] for _ in range(2))
    best = -1
    keep = 1 - settings["dropout"]
    for epoch in range(1, settings["epochs"] + 1):
        mask = (rng.random((*x.shape[:2], width)) < keep) / keep
        inputs = x if augment is None else augment(x)
        _, grads = gnn.objective(
            params,
            inputs,
            p,
            train.y,
            mask,
            settings["positive_weight"],
            settings["l2"],
        )
        for w, m, v, g in zip(params, first, second, grads):
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g * g
            w -= (
                settings["lr"]
                * (m / (1 - 0.9**epoch))
                / (np.sqrt(v / (1 - 0.999**epoch)) + 1e-8)
            )
        pred = expit(gnn.forward(params, xv, pv)[0])
        if mode == "B":
            pred[~valid.available] = train.y.mean()
        value = ap(valid.y, pred)
        if value > best:
            best = value
            checkpoint = Network(
                [w.copy() for w in params],
                seed,
                kind,
                mode,
                depth,
                epoch,
                value,
                train.y.mean(),
            )
        elif epoch - checkpoint.epoch >= settings["patience"]:
            break
    return checkpoint
