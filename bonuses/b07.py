"""Hide the entire B block, including its presence bit, for selected subjects."""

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


def drop(x, rng, rate):
    output = x.copy()
    output[rng.random(len(x)) < rate, :, 6:] = 0
    return output


def experiment(root, out, options, cfg, state, test, reference):
    train, tune, scale = inputs(root, cfg, state)
    preds = []
    for seed in cfg["seeds"]:
        rng = np.random.default_rng(seed + 200)

        def augment(x):
            return drop(x, rng, options["rate"])

        model = train_one(train, tune, scale, cfg["network"], seed, augment=augment)
        preds.append(model.predict(test, scale))
    arrays = {"real": reference["real"], "drop": np.stack(preds)}
    report(out, test, arrays, [("drop", "real")], cfg)
    from src.statistical_analysis import comparison

    for key, index in [("absent", ~test.available), ("present", test.available)]:
        comparison(
            test.y[index],
            {name: p.mean(0)[index] for name, p in arrays.items()},
            [("drop", "real")],
            cfg,
        ).to_csv(out / f"{key}_intervals.csv", index=False)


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
