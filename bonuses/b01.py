"""Outcome association for a fixed-size prediction set."""

import argparse
import json
from pathlib import Path
from threadpoolctl import threadpool_limits
from src.data import load
from src.evaluation import restore, read_scores
import numpy as np
import pandas as pd
from src.data import keys, aligned, KEY
from src.metrics import ranks
from src.visualization import plt, save, BLUE, RUST


def overlap(prob, intervention, k):
    return 2 * ((ranks(prob) <= k) * intervention).sum(1) / (k + intervention.sum(1))


def association(values, outcome, settings):
    rng = np.random.default_rng(settings["seed"])
    a, b = values[outcome], values[~outcome]
    if not len(a) or not len(b):
        raise ValueError("Both outcome groups are required")
    diff = a.mean() - b.mean()
    n = settings["permutations"]
    samples = rng.permuted(np.broadcast_to(values, (n, len(values))), axis=1)
    null = samples[:, : len(a)].mean(1) - samples[:, len(a) :].mean(1)
    p = (1 + np.sum(np.abs(null) >= abs(diff) - 1e-12)) / (n + 1)

    def boot(x):
        return rng.choice(x, (settings["draws"], len(x))).mean(1)

    lo, hi = np.quantile(boot(a) - boot(b), [0.025, 0.975])
    return dict(
        n1=len(a),
        n0=len(b),
        mean1=a.mean(),
        mean0=b.mean(),
        effect=diff,
        low=lo,
        high=hi,
        p=p,
    )


def experiment(root, out, options, cfg, state, test, reference):
    probs = reference[state["choice"]].mean(0)
    exported = pd.read_csv("predictions.csv")
    np.testing.assert_allclose(
        aligned(exported, keys(test.ids)).prob_abnormal.to_numpy(),
        probs.ravel(),
        atol=1e-14,
    )
    outcome = (
        pd.read_csv(
            root / "subjects.csv", usecols=["subject_id", "engel_1_seizure_free"]
        )
        .set_index("subject_id")
        .loc[test.ids]
        .iloc[:, 0]
        .to_numpy()
    )
    labels = pd.read_csv(
        root / "node_labels.csv", usecols=KEY + ["resected"]
    ).set_index(KEY, verify_integrity=True)
    mask = labels.loc[keys(test.ids), "resected"].to_numpy().reshape(probs.shape)
    if not np.isin(outcome, [0, 1]).all() or not np.isin(mask, [0, 1]).all():
        raise ValueError("Expected binary masks and outcomes")
    values = overlap(probs, mask, options["k"])
    stats = association(values, outcome.astype(bool), options)
    pd.DataFrame([stats]).to_csv(out / "association.csv", index=False)
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for i, color in enumerate([BLUE, RUST]):
        x = values[outcome == i]
        ax.scatter(
            i + np.linspace(-0.09, 0.09, len(x)), np.sort(x), color=color, alpha=0.75
        )
        ax.hlines(x.mean(), i - 0.2, i + 0.2, color="black")
    ax.set(
        xticks=[0, 1],
        xticklabels=["Outcome 0", "Outcome 1"],
        ylabel="Top-five intervention Dice",
        xlim=(-0.5, 1.5),
    )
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
