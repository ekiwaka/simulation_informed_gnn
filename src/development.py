"""Fit predictors before opening the reporting split."""

import logging
import numpy as np
import pandas as pd
from . import baseline, simulation
from .data import load, split_validation
from .metrics import score
from .multimodal import SETTINGS
from .preprocessing import Scale
from .training import train_one


def raw_predictions(state, data):
    scale = state["scale"]
    output = {"logistic": baseline.predict(state["baseline"], scale, data)[None]}
    for name, models in state["models"].items():
        output[name] = np.stack([model.predict(data, scale) for model in models])
    return output


def develop(root, cfg, out):
    train, val = load(root, "train"), load(root, "val")
    tune, cal = split_validation(val, cfg["split_seed"])
    scale = Scale.fit(train)
    estimator, grid = baseline.tune(train, tune, scale, cfg)
    pd.DataFrame(grid).to_csv(out / "baseline_grid.csv", index=False)
    state = dict(scale=scale, baseline=estimator, models={})
    for name, (kind, mode) in SETTINGS.items():
        logging.info("Training %s", name)
        state["models"][name] = [
            train_one(train, tune, scale, cfg["network"], seed, kind, mode)
            for seed in cfg["seeds"]
        ]
    result = raw_predictions(state, val)
    standalone = score(val.y, val.sim)
    pd.DataFrame(
        [
            dict(
                **standalone,
                minimum=val.sim.min(),
                maximum=val.sim.max(),
                mean=val.sim.mean(),
                brier=np.mean((val.sim - val.y) ** 2)
            )
        ]
    ).to_csv(out / "validation_simulation.csv", index=False)
    ml = result["real"].mean(0)
    diagnostics = simulation.agreement(val, ml, cfg["overlap_k"])
    diagnostics.to_csv(out / "validation_agreement.csv", index=False)
    return state, result, train, val, tune, cal


def select(state, result, train, val, tune, cal, cfg, out):
    from .metrics import ap

    mask = np.isin(val.ids, tune.ids)
    fit = ~mask
    calibration = {
        name: simulation.calibrator(result[name][:, fit].mean(0), cal.y)
        for name in ("real", "logistic")
    }
    calibration["simulation"] = simulation.calibrator(cal.sim, cal.y)
    if any(model.coef_.item() <= 0 for model in calibration.values()):
        raise ValueError("Calibration would reverse a ranking")
    state["calibration"] = calibration
    cutoff = cfg["confidence_cutoff"]
    grid = []
    for share in cfg["fusion_weights"]:
        arrays = simulation.fuse(val, result, calibration, share, cutoff)
        value = ap(tune.y, arrays["informed"].mean(0)[mask])
        grid.append(dict(weight=share, ap=value, prevalence=tune.y.mean()))
    pd.DataFrame(grid).to_csv(out / "fusion_grid.csv", index=False)
    state["weight"] = max(grid, key=lambda x: x["ap"])["weight"]
    state["cutoff"] = cutoff
    arrays = simulation.fuse(val, result, calibration, state["weight"], cutoff)
    candidates = ["logistic", "real", "simulation", "average", "informed"]
    options = {name: ap(tune.y, arrays[name].mean(0)[mask]) for name in candidates}
    state["choice"] = max(options, key=options.get)
    rows = []
    for name, p in arrays.items():
        for group, index in {
            "tune": mask,
            "validation": np.ones(len(mask), bool),
            "low": val.confidence <= cutoff,
            "high": val.confidence > cutoff,
        }.items():
            rows.append(
                dict(
                    model=name,
                    group=group,
                    subjects=index.sum(),
                    **score(val.y[index], p.mean(0)[index])
                )
            )
    pd.DataFrame(rows).to_csv(out / "validation_metrics.csv", index=False)
    checks = []
    for name, model in calibration.items():
        p = arrays[name].mean(0)[mask]
        checks.append(
            dict(
                model=name,
                intercept=model.intercept_.item(),
                slope=model.coef_.item(),
                raw_brier=np.mean((p - tune.y) ** 2),
                adjusted_brier=np.mean((simulation.calibrated(model, p) - tune.y) ** 2),
            )
        )
    pd.DataFrame(checks).to_csv(out / "calibration.csv", index=False)
    return dict(
        tune=tune.ids.tolist(),
        calibration=cal.ids.tolist(),
        tune_prevalence=tune.y.mean(),
        candidate_ap=options,
        choice=state["choice"],
        simulation_weight=state["weight"],
        baseline_C=state["baseline"].C,
        baseline_positive_weight=state["baseline"].class_weight[1],
        epochs={k: [m.epoch for m in v] for k, v in state["models"].items()},
    )
