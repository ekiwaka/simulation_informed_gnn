"""Vary propagation depth with fixed trainable parameter count."""

import argparse
import json
from pathlib import Path
from threadpoolctl import threadpool_limits
from src.data import load
from src.evaluation import restore, read_scores
from src.training import train_one
from src.evaluation import save_results
from src.visualization import contrasts
from src.data import split_validation
import numpy as np
import pandas as pd
from src.graph_ablations import operator


def dispersion(p, hidden):
    return np.var(p @ hidden, axis=1).mean() / np.var(hidden, axis=1).mean()


def experiment(root, out, options, cfg, state, test, reference):
    arrays = {"real": reference["real"]}
    rows = []
    train, tune, scale = inputs(root, cfg, state)
    for depth in options["depths"]:
        models = (
            state["models"]["real"]
            if depth == 1
            else [
                train_one(train, tune, scale, dict(cfg["network"], depth=depth), s)
                for s in cfg["seeds"]
            ]
        )
        p = operator(test.graph, "real", 0, depth)
        for model in models:
            w, b = model.params[:2]
            h = np.maximum(0, scale.transform(test) @ w + b)
            rows.append(dict(depth=depth, seed=model.seed, ratio=dispersion(p, h)))
        if depth != 1:
            arrays[f"depth{depth}"] = np.stack([m.predict(test, scale) for m in models])
    pd.DataFrame(rows).to_csv(out / "dispersion.csv", index=False)
    report(out, test, arrays, [(k, "real") for k in arrays if k != "real"], cfg)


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
