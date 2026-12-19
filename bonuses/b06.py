"""Tune deterministic histogram gradient boosting on the same rows."""

import argparse
import json
from pathlib import Path
from threadpoolctl import threadpool_limits
from src.data import load
from src.evaluation import restore, read_scores
from src.evaluation import save_results
from src.visualization import contrasts
from src.data import split_validation
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from src.baseline import rows
from src.metrics import ap


def estimator(leaves, iterations, weight):
    return HistGradientBoostingClassifier(
        learning_rate=0.07,
        max_iter=iterations,
        max_leaf_nodes=leaves,
        l2_regularization=1.0,
        class_weight={0: 1, 1: weight},
        early_stopping=False,
        random_state=11,
    )


def experiment(root, out, options, cfg, state, test, reference):
    train, tune, scale = inputs(root, cfg, state)
    x, v, t = [rows(scale.transform(d)) for d in (train, tune, test)]
    grid = []
    best = -1
    for leaves in options["leaves"]:
        for n in options["iterations"]:
            for weight in options["positive_weights"]:
                model = estimator(leaves, n, weight).fit(x, train.y.ravel())
                value = ap(tune.y, model.predict_proba(v)[:, 1])
                grid.append(
                    dict(
                        leaves=leaves,
                        iterations=n,
                        weight=weight,
                        ap=value,
                        prevalence=tune.y.mean(),
                    )
                )
                if value > best:
                    best = value
                    chosen = model
    pd.DataFrame(grid).to_csv(out / "grid.csv", index=False)
    scores = chosen.predict_proba(t)[:, 1].reshape(1, len(test.ids), -1)
    report(
        out,
        test,
        {"real": reference["real"], "logistic": reference["logistic"], "trees": scores},
        [("real", "trees"), ("trees", "logistic")],
        cfg,
    )


def inputs(root, cfg, state):
    tune, _ = split_validation(load(root, "val"), cfg["split_seed"])
    return load(root, "train"), tune, state["scale"]


def report(out, test, arrays, pairs, cfg):
    intervals = save_results(out, test, arrays, pairs, cfg)
    contrasts(intervals, out / "figure.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    root = parser.parse_args().data_dir
    folder = Path(__file__).with_suffix("")
    options = json.loads((folder / "config.json").read_text())
    out = folder / "results"
    out.mkdir(exist_ok=True)
    with threadpool_limits(1):
        cfg, state = restore(root)
        test = load(root, "test")
        experiment(root, out, options, cfg, state, test, read_scores(test))


if __name__ == "__main__":
    main()
