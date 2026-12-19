"""3. Weighted mean GraphSAGE with a shared node encoder and binary readout."""

import numpy as np
from scipy.special import expit


def initialize(dim, width, rng):
    return [
        rng.normal(0, np.sqrt(2 / dim), (dim, width)),
        np.zeros(width),
        rng.normal(0, np.sqrt(1 / (2 * width)), (2 * width, 1)),
        np.zeros(1),
    ]


def forward(params, x, p, mask=1.0):
    w, b, v, c = params
    hidden = np.maximum(0, x @ w + b) * mask
    joined = np.concatenate([hidden, p @ hidden], axis=-1)
    return (joined @ v + c)[..., 0], joined


def objective(params, x, p, y, mask, positive_weight, l2):
    """Differentiate the weighted BCE through both copies of the encoder."""
    w, _, v, _ = params
    logits, joined = forward(params, x, p, mask)
    weight = 1 + (positive_weight - 1) * y
    loss = np.mean(weight * (np.logaddexp(0, logits) - y * logits)) + l2 / 2 * (
        (w * w).sum() + (v * v).sum()
    )
    delta = ((expit(logits) - y) * weight / y.size)[..., None]
    direct, message = np.split(delta @ v.T, 2, axis=-1)
    # A row-normalised graph need not be symmetric.
    dh = (direct + p.swapaxes(1, 2) @ message) * mask * (joined[:, :, : w.shape[1]] > 0)
    grads = [
        (x.swapaxes(1, 2) @ dh).sum(0) + l2 * w,
        dh.sum((0, 1)),
        (joined.swapaxes(1, 2) @ delta).sum(0) + l2 * v,
        delta.sum((0, 1)),
    ]
    return loss, grads
