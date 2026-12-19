"""7. Sequential development, freeze and one fixed evaluation."""

import argparse
from .evaluation import digest, fingerprint, save_results
import json
import logging
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import development, reporting, simulation, visualization
from .data import load, subjects
from .metrics import score
from .statistical_analysis import comparison

PAIRS = [
    ("real", "logistic"),
    ("real", "identity"),
    ("real", "shuffled"),
    ("real", "A"),
    ("real", "B"),
    ("informed", "real"),
    ("informed", "simulation"),
    ("informed", "average"),
]


def freeze(root, cfg, out):
    state, result, train, val, tune, cal = development.develop(root, cfg, out)
    selected = development.select(state, result, train, val, tune, cal, cfg, out)
    joblib.dump(state, out / "models.joblib", compress=3)
    manifest = dict(
        config=cfg,
        data_sha256=fingerprint(root),
        selection=selected,
        preprocessing="Observed train z scores, zero fill and B flag. B-only absent uses training prevalence.",
        models="Weighted mean GraphSAGE, logistic and independent simulation. See settings and epochs.",
        settings=development.SETTINGS,
        decision="Maximum tuning AP, in listed order on ties. No seed selection.",
        fusion="Calibrate clipped logits on reserved validation subjects. Average probabilities or gate by confidence.",
        intervals="Paired subject percentile 95%, point estimates on mean probabilities",
        pairs=PAIRS,
        model_sha256=digest(out / "models.joblib"),
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    logging.info("Frozen choice %s", state["choice"])
    return state, train, val


def evaluate(root, cfg, base, state, train, val):
    out = base / "results"
    test = load(root, "test")
    pd.DataFrame([score(test.y, test.sim)]).to_csv(out / "standalone.csv", index=False)
    raw = development.raw_predictions(state, test)
    diagnostics = simulation.agreement(test, raw["real"].mean(0), cfg["overlap_k"])
    diagnostics.to_csv(out / "test_agreement.csv", index=False)
    arrays = simulation.fuse(
        test, raw, state["calibration"], state["weight"], state["cutoff"]
    )
    preds = {name: p.mean(0) for name, p in arrays.items()}
    chosen = state["choice"]
    final = preds[chosen]
    if chosen in state["calibration"]:
        final = simulation.calibrated(state["calibration"][chosen], final)
    reporting.export(base / "predictions.csv", test.ids, final)
    intervals = save_results(out, test, arrays, PAIRS, cfg)
    (out / "scores.sha256").write_text(digest(out / "scores.npz") + "\n")
    present = test.available
    comparison(
        test.y[present],
        {k: preds[k][present] for k in ["real", "A", "B"]},
        [("real", "A"), ("real", "B")],
        cfg,
    ).to_csv(out / "present_differences.csv", index=False)
    regions = pd.read_csv(root / "region_names.csv").set_index("node_id").region
    reporting.node_analysis(test, preds["logistic"], preds["real"], regions).to_csv(
        out / "node_changes.csv", index=False
    )
    audit = pd.DataFrame(
        [
            dict(
                split=name,
                subjects=len(d.ids),
                nodes=d.y.size,
                positives=int(d.y.sum()),
                prevalence=d.y.mean(),
                absent=int((~d.available).sum()),
                missing_cells=np.isnan(d.a).sum(),
                missing_A=np.isnan(d.a).mean(),
                density=(d.graph > 0).mean() * 68 / 67,
            )
            for name, d in zip(["train", "val", "test"], [train, val, test])
        ]
    )
    audit.to_csv(out / "cohort.csv", index=False)
    visualization.figures(
        base / "figures",
        test,
        preds,
        audit,
        intervals,
        {
            "Validation": pd.read_csv(out / "validation_agreement.csv"),
            "Test": diagnostics,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--config", type=Path, default=Path("configs/default.json"))
    parser.add_argument(
        "--mode", choices=["full", "develop", "smoke", "check"], default="full"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    start = time.perf_counter()
    root = args.data_dir
    if args.mode == "check":
        meta = subjects(root)
        reporting.validate(
            pd.read_csv("predictions.csv"), meta.index[meta.split == "test"]
        )
        logging.info("Verified all 1,904 test predictions")
        return
    cfg = json.loads(args.config.read_text())
    base = Path(".") if args.mode == "full" else Path("." + args.mode)
    if args.mode == "smoke":
        cfg["network"].update(epochs=3, patience=2)
        cfg["seeds"] = cfg["seeds"][:1]
        cfg["logistic_C"] = [0.1]
        cfg["logistic_weights"] = [1]
    out = base / "results"
    for folder in (out, base / "figures"):
        folder.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(1):
        bundle = freeze(root, cfg, out)
        if args.mode == "full":
            evaluate(root, cfg, base, *bundle)
    logging.info("%s completed in %.1f seconds", args.mode, time.perf_counter() - start)


if __name__ == "__main__":
    main()
