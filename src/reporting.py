"""6 / 7. Subject subsets, single-seed and ensemble results, export contract."""

import numpy as np
import pandas as pd
from .data import keys, KEY
from .metrics import score, ranks, hits, NAMES


def summarize(data, arrays, seeds):
    records = []
    summaries = []
    for group, mask in [
        ("all", np.ones(len(data.ids), bool)),
        ("present", data.available),
        ("absent", ~data.available),
    ]:
        y = data.y[mask]
        for name, p in arrays.items():
            common = dict(
                group=group,
                model=name,
                subjects=len(y),
                nodes=y.size,
                positives=int(y.sum()),
            )
            values = [score(y, s[mask]) for s in p]
            for seed, item in zip(seeds if len(p) > 1 else ["fixed"], values):
                records.append(dict(**common, seed=seed, **item))
            ensemble = score(y, p.mean(0)[mask])
            row = dict(**common, **ensemble)
            for metric in NAMES:
                numbers = [s[metric] for s in values]
                row[metric + "_mean"] = np.mean(numbers)
                row[metric + "_sd"] = (
                    np.std(numbers, ddof=1) if len(values) > 1 else np.nan
                )
            summaries.append(row)
    return pd.DataFrame(summaries), pd.DataFrame(records)


def node_analysis(data, base, real, regions):
    y = data.y
    degree = (data.graph > 0).sum(-1)
    strength = data.graph.sum(-1)
    local = (data.graph @ y[..., None])[..., 0] / np.maximum(strength, 1e-12)
    table = keys(data.ids).to_frame(index=False)
    table["region"] = table.node_id.map(regions)
    for name, value in dict(
        label=y,
        baseline_rank=ranks(base),
        real_rank=ranks(real),
        rank_gain=ranks(base) - ranks(real),
        change=hits(y, real).astype(int) - hits(y, base).astype(int),
        degree=degree,
        strength=strength,
        positive_neighbor_mass=local,
        missing_A=np.isnan(data.a).sum(2),
        available=np.broadcast_to(data.available[:, None], y.shape),
    ).items():
        table[name] = value.ravel()
    return table


def validate(frame, ids):
    if (
        list(frame.columns) != KEY + ["prob_abnormal"]
        or len(frame) != 1904
        or len(set(ids)) != 28
        or not pd.api.types.is_integer_dtype(frame.node_id)
        or not pd.MultiIndex.from_frame(frame[KEY]).equals(keys(sorted(ids)))
        or not pd.api.types.is_numeric_dtype(frame.prob_abnormal)
        or not frame.prob_abnormal.between(0, 1).all()
    ):
        raise ValueError(
            "Invalid test prediction schema, ordering, coverage or probability"
        )


def export(path, ids, p):
    frame = keys(ids).to_frame(index=False)
    frame["prob_abnormal"] = p.ravel()
    validate(frame, ids)
    frame.to_csv(path, index=False)
    validate(pd.read_csv(path), ids)
