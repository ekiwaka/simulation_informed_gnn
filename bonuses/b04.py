"""Permute undirected positive weights within each subject."""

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
from dataclasses import replace


def permute(graph, seed):
    rng = np.random.default_rng(seed)
    result = np.zeros_like(graph)
    for source, target in zip(graph, result):
        i, j = np.nonzero(np.triu(source, 1))
        target[i, j] = target[j, i] = rng.permutation(source[i, j])
    return result


def experiment(root, out, options, cfg, state, test, reference):
    train, tune, scale = inputs(root, cfg, state)
    predictions = []
    for seed in cfg["seeds"]:
        a, b, c = [
            replace(d, graph=permute(d.graph, seed + offset))
            for d, offset in zip((train, tune, test), options["offsets"])
        ]
        predictions.append(
            train_one(a, b, scale, cfg["network"], seed).predict(c, scale)
        )
    report(
        out,
        test,
        {"real": reference["real"], "permuted": np.stack(predictions)},
        [("real", "permuted")],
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
