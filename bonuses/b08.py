"""Stack raw logits using a confidence interaction on reserved validation subjects."""

import argparse
import json
from pathlib import Path
from threadpoolctl import threadpool_limits
from src.evaluation import restore, read_scores
from src.evaluation import save_results
from src.visualization import contrasts
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from src.simulation import logits
from src.data import load, split_validation


def design(ml, sim, confidence):
    c = np.broadcast_to(confidence[:, None], sim.shape) - 0.5
    return np.stack([logits(ml), logits(sim), c, logits(sim) * c], axis=-1).reshape(
        -1, 4
    )


def experiment(root, out, options, cfg, state, test, reference):
    _, cal = split_validation(load(root, "val"), cfg["split_seed"])
    ml = np.mean(
        [m.predict(cal, state["scale"]) for m in state["models"]["real"]], axis=0
    )
    model = LogisticRegression(C=options["C"], max_iter=500, tol=1e-8)
    model.fit(design(ml, cal.sim, cal.confidence), cal.y.ravel())
    pd.DataFrame(
        [np.r_[model.intercept_, model.coef_.ravel()]],
        columns=["constant", "ml", "sim", "confidence_centered", "interaction"],
    ).to_csv(out / "coefficients.csv", index=False)
    arrays = {k: reference[k] for k in ["real", "simulation", "average", "informed"]}
    x = design(arrays["real"].mean(0), test.sim, test.confidence)
    arrays["stack"] = model.predict_proba(x)[:, 1].reshape(1, len(test.ids), -1)
    report(out, test, arrays, [("stack", k) for k in arrays if k != "stack"], cfg)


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
