"""Threshold each graph at a quantile of its positive undirected edges."""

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
from dataclasses import replace


def sparse(graph, q):
    result = graph.copy()
    for g in result:
        if g.any():
            g[g < np.quantile(g[np.triu(g) > 0], q)] = 0
    return result


def experiment(root, out, options, cfg, state, test, reference):
    train, tune, scale = inputs(root, cfg, state)
    arrays = {"real": reference["real"]}
    rows = []
    for q in options["quantiles"]:
        a, b, c = [replace(d, graph=sparse(d.graph, q)) for d in (train, tune, test)]
        g = c.graph
        key = "real" if q == 0 else f"q{int(q*100)}"
        rows.append(
            dict(
                model=key,
                edges=np.count_nonzero(g) // 2,
                retained=np.count_nonzero(g) / np.count_nonzero(test.graph),
                density=np.count_nonzero(g) / (len(g) * 68 * 67),
                isolated=(g.sum(2) == 0).sum(),
            )
        )
        if q > 0:
            arrays[key] = np.stack(
                [
                    train_one(a, b, scale, cfg["network"], s).predict(c, scale)
                    for s in cfg["seeds"]
                ]
            )
    pd.DataFrame(rows).to_csv(out / "graphs.csv", index=False)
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
