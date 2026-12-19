"""6. Figures use only the frozen evaluation and its descriptive audit."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve

TEAL = "#00756d"
BLUE = "#235782"
RUST = "#b44b23"


def save(fig, path):
    for ax in fig.axes:
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.17)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def figures(folder, test, preds, audit, intervals, diagnostics):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    for ax, key, label in zip(
        axes, ["prevalence", "missing_A"], ["Positive nodes (%)", "Missing A cells (%)"]
    ):
        ax.bar(audit.split, 100 * audit[key], color=[BLUE, TEAL, RUST])
        ax.set_title(label)
    save(fig, folder / "cohort.png")
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, color in zip(
        ["logistic", "real", "simulation", "average", "informed"],
        [BLUE, TEAL, "#70539a", "#756759", RUST],
    ):
        precision, recall, _ = precision_recall_curve(
            test.y.ravel(), preds[name].ravel()
        )
        ax.step(recall, precision, where="post", label=name, color=color, lw=1.45)
    ax.axhline(test.y.mean(), ls="--", label="prevalence", color="#333333")
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision")
    ax.legend(frameon=False, fontsize=8)
    save(fig, folder / "precision_recall.png")
    contrasts(intervals, folder / "contrasts.png")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True)
    for ax, (title, frame) in zip(axes, diagnostics.items()):
        for flag, color in [(0, RUST), (1, BLUE)]:
            group = frame[frame.available == flag]
            ax.scatter(
                group.confidence,
                group.disagreement,
                color=color,
                label=["B absent", "B present"][flag],
                alpha=0.8,
                s=30,
            )
        ax.set(
            title=title,
            xlabel="Simulation confidence",
            xlim=(0, 1.02),
            ylim=(-0.06, 1.1),
        )
        ax.axvline(0.5, color="0.4", ls=":")
    axes[0].set_ylabel("1 − top-five overlap")
    axes[1].legend(frameon=False, fontsize=8)
    save(fig, folder / "agreement.png")


def contrasts(intervals, path):
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    ax.axvline(0, color="0.4", ls=":")
    for i, row in enumerate(intervals.query("metric=='ap'").itertuples()):
        ax.plot([row.low, row.high], [i, i], color=BLUE)
        ax.scatter(row.delta, i, color=TEAL, s=35, zorder=3)
    ax.set_yticks(
        range(i + 1),
        [f"{r.left} − {r.right}" for r in intervals.query("metric=='ap'").itertuples()],
    )
    ax.invert_yaxis()
    ax.set_xlabel("Δ average precision with 95% paired subject intervals")
    save(fig, path)
