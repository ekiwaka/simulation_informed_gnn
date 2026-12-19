"""1. Validate keys before converting any node table to subject-major arrays."""

from dataclasses import dataclass, fields
from pathlib import Path
import numpy as np
import pandas as pd

N = 68
KEY = ["subject_id", "node_id"]
A = "ct_z gmv_z sa_z curv_z t1t2_z lgi_z".split()
B = "rel_delta rel_theta rel_alpha rel_beta rel_gamma spike_rate hfo_rate".split()


@dataclass(frozen=True)
class Cohort:
    ids: np.ndarray
    a: np.ndarray
    b: np.ndarray
    available: np.ndarray
    graph: np.ndarray
    sim: np.ndarray
    confidence: np.ndarray
    y: np.ndarray

    def subset(self, index):
        return Cohort(*(getattr(self, f.name)[index] for f in fields(self)))


def subjects(root: Path):
    frame = pd.read_csv(
        root / "subjects.csv",
        usecols=["subject_id", "split", "n_nodes", "modality_B_available"],
    )
    if (
        len(frame) != 140
        or frame.isna().any().any()
        or not frame.subject_id.is_unique
        or not frame.subject_id.str.fullmatch(r"sub-\d{3}").all()
        or frame.split.value_counts().to_dict() != {"train": 84, "val": 28, "test": 28}
        or not frame.n_nodes.eq(N).all()
        or not frame.modality_B_available.isin([0, 1]).all()
    ):
        raise ValueError(
            "Invalid subjects, overlapping IDs, split counts, node counts or B flags"
        )
    return frame.sort_values("subject_id").set_index("subject_id")


def keys(ids):
    return pd.MultiIndex.from_product([ids, range(N)], names=KEY)


def aligned(frame, expected):
    indexed = frame.set_index(KEY, verify_integrity=True)
    if not indexed.index.sort_values().equals(expected.sort_values()):
        raise ValueError("Unexpected, missing or invalid subject/node key")
    return indexed.loc[expected]


def adjacency(path):
    matrix = np.load(path, allow_pickle=False)
    if (
        matrix.shape != (N, N)
        or matrix.dtype != np.float32
        or not np.isfinite(matrix).all()
        or matrix.min() < 0
        or matrix.diagonal().any()
        or not np.array_equal(matrix, matrix.T)
    ):
        raise ValueError(f"Invalid weighted adjacency at {path}")
    return matrix.astype(float)


def load(root: Path, split: str):
    meta = subjects(root)
    ids = meta.index[meta.split == split].to_numpy()
    if not len(ids):
        raise ValueError(f"Unknown split {split}")
    available = meta.loc[ids, "modality_B_available"].to_numpy(bool)
    regions = (
        pd.read_csv(root / "region_names.csv")
        .set_index("node_id", verify_integrity=True)
        .sort_index()
    )
    if not regions.index.equals(pd.Index(range(N))) or regions.region.isna().any():
        raise ValueError("Invalid region lookup")
    expected_files = {f"{sid}_adj.npy" for sid in meta.index}
    if {p.name for p in (root / "adjacency").glob("*.npy")} != expected_files:
        raise ValueError("Missing or unexpected subject adjacency file")

    def table(name, columns, has_region=True):
        use = KEY + columns + (["region"] if has_region else [])
        frame = pd.read_csv(root / f"{name}.csv", usecols=use)
        source = (
            meta.index[meta.modality_B_available == 1]
            if name == "modality_B"
            else meta.index
        )
        ordered = aligned(frame, keys(source))
        part = ordered.reindex(keys(ids))
        if has_region:
            valid = available if name == "modality_B" else np.ones(len(ids), bool)
            if not (
                part.region.to_numpy().reshape(-1, N)[valid]
                == regions.region.to_numpy()
            ).all():
                raise ValueError(f"{name} disagrees with region lookup")
        values = part[columns].to_numpy(float).reshape(len(ids), N, -1)
        if np.isinf(values).any():
            raise ValueError(f"Non-finite values in {name}")
        return values

    a, b = table("modality_A", A), table("modality_B", B)
    scores = table("simulation_scores", ["sim_score", "sim_confidence"], False)
    y = table("node_labels", ["is_abnormal"])[..., 0]
    if not np.isin(y, [0, 1]).all() or not np.all((y.sum(1) > 0) & (y.sum(1) < N)):
        raise ValueError("Expected binary labels and both classes per graph")
    if (
        not np.all((scores >= 0) & (scores <= 1))
        or np.ptp(scores[:, :, 1], axis=1).any()
    ):
        raise ValueError("Invalid simulation scores or inconsistent confidence")
    if not np.isfinite(b[available]).all() or not np.isnan(b[~available]).all():
        raise ValueError(
            "Modality B disagrees with availability flags or has incomplete rows"
        )
    graph = np.stack([adjacency(root / "adjacency" / f"{sid}_adj.npy") for sid in ids])
    return Cohort(ids, a, b, available, graph, scores[:, :, 0], scores[:, 0, 1], y)


def split_validation(val, seed):
    """Hold out half of each availability stratum for calibration and stacking."""
    rng = np.random.default_rng(seed)
    fit = np.zeros(len(val.ids), bool)
    for flag in [False, True]:
        group = np.flatnonzero(val.available == flag)
        fit[rng.permutation(group)[: len(group) // 2]] = True
    return val.subset(~fit), val.subset(fit)
