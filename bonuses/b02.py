"""Measure the spread of the five independently initialised fusion members."""

import argparse
import json
from pathlib import Path
from threadpoolctl import threadpool_limits
from src.data import load
from src.evaluation import restore, read_scores
import numpy as np
import pandas as pd
from src.data import keys
from src.visualization import plt, save, TEAL


def spread(p):
    return np.std(p, axis=0, ddof=1)


def experiment(root, out, options, cfg, state, test, reference):
    members = reference[state["choice"]]
    p = members.mean(0)
    frame = keys(test.ids).to_frame(index=False)
    frame["probability"] = p.ravel()
    frame["sd"] = spread(members).ravel()
    frame["squared_error"] = ((test.y - p) ** 2).ravel()
    frame["available"] = np.repeat(test.available, p.shape[1])
    frame["gap"] = np.abs(reference["real"].mean(0) - test.sim).ravel()
    frame["bin"] = pd.qcut(frame.sd, options["bins"], labels=False) + 1
    frame.to_csv(out / "uncertainty.csv", index=False)
    for key in ["bin", "available"]:
        table = frame.groupby(key).agg(
            nodes=("sd", "size"),
            mean_sd=("sd", "mean"),
            mse=("squared_error", "mean"),
            gap=("gap", "mean"),
        )
        table.to_csv(out / f"{key}.csv")
    means = frame.groupby("subject_id")[["sd", "squared_error", "gap"]].mean()
    means.corr(method="spearman").to_csv(out / "subject_correlations.csv")
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(
        range(1, options["bins"] + 1),
        frame.groupby("bin").squared_error.mean(),
        color=TEAL,
    )
    ax.set(xlabel="Ensemble spread quintile (low to high)", ylabel="Mean squared error")
    save(fig, out / "figure.png")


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
