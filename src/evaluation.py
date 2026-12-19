"""6. Reusable reporting and verification of locally generated model artefacts."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from . import reporting
from .statistical_analysis import comparison


def save_results(out, test, arrays, pairs, cfg):
    preds = {name: p.mean(0) for name, p in arrays.items()}
    np.savez_compressed(out / "scores.npz", ids=test.ids.astype(str), **arrays)
    table, seeds = reporting.summarize(test, arrays, cfg["seeds"])
    table.to_csv(out / "consolidated_results.csv", index=False)
    seeds.to_csv(out / "seeds.csv", index=False)
    intervals = comparison(test.y, preds, pairs, cfg)
    intervals.to_csv(out / "differences.csv", index=False)
    return intervals


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def fingerprint(root):
    h = hashlib.sha256()
    for file in sorted([*root.glob("*.csv"), *root.glob("adjacency/*.npy")]):
        h.update(file.relative_to(root).as_posix().encode())
        h.update(file.read_bytes())
    return h.hexdigest()


def restore(root, result=Path("results")):
    """Only load trusted local runs. Hash checks detect stale files, not malicious pickles."""
    spec = json.loads((result / "manifest.json").read_text())
    cfg = json.loads(Path("configs/default.json").read_text())
    if (
        spec["config"] != cfg
        or spec["data_sha256"] != fingerprint(root)
        or digest(result / "models.joblib") != spec["model_sha256"]
    ):
        raise ValueError(
            "Data, model or configuration changed. Regenerate the core run."
        )
    return cfg, joblib.load(result / "models.joblib")


def read_scores(test):
    folder = Path("results")
    if digest(folder / "scores.npz") != (folder / "scores.sha256").read_text().strip():
        raise ValueError("Score file has changed")
    with np.load(folder / "scores.npz", allow_pickle=False) as saved:
        if not np.array_equal(test.ids, saved["ids"]):
            raise ValueError("Subject order mismatch")
        return {k: saved[k] for k in saved.files if k != "ids"}
