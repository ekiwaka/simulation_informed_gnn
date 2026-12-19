"""1 / 4. Fit observed moments on training subjects only."""

from dataclasses import dataclass
import numpy as np
from .data import Cohort


@dataclass
class Scale:
    mean: np.ndarray
    sd: np.ndarray

    @classmethod
    def fit(cls, train: Cohort):
        x = np.concatenate([train.a, train.b], axis=-1)
        mu = np.nanmean(x, axis=(0, 1))
        sd = np.nanstd(x, axis=(0, 1))
        if not np.isfinite(mu).all():
            raise ValueError("No training observations for a feature")
        return cls(mu, np.where(sd > 0, sd, 1.0))

    def transform(self, data: Cohort, mode="AB"):
        x = np.concatenate([data.a, data.b], axis=-1)
        z = np.nan_to_num((x - self.mean) / self.sd)
        flag = np.broadcast_to(data.available[:, None, None], z[:, :, :1].shape)
        blocks = {"A": z[:, :, :6], "B": np.concatenate([z[:, :, 6:], flag], axis=-1)}
        if mode not in ("A", "B", "AB"):
            raise ValueError("Unknown modality setting")
        return np.concatenate([blocks[k] for k in mode], axis=-1)
