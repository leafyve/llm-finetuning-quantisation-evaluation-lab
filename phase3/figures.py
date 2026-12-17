"""Create plots only from verified histories and paired records."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .io import OUT, read


def draw(stats, primary):
    blue = "#1d577c"
    orange = "#c05621"
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
    for name, color in [("planner-207", blue), ("planner-901", orange)]:
        data = read(OUT / (name + ".json"))
        for ax, key, label in zip(
            axes,
            ["loss", "eval_loss"],
            ["Training intervals", "Development at epoch end"],
        ):
            points = [(r["step"], r[key]) for r in data["history"] if key in r]
            ax.plot(
                *zip(*points),
                color=color,
                label=f"Seed {data['seed']}",
                marker="o",
                ms=4,
            )
            ax.set_xlabel("Optimiser step")
            ax.set_title(label, loc="left")
            ax.grid(axis="y", alpha=0.22)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Completion cross-entropy")
    axes[0].set_yscale("log")
    axes[0].set_title("Training intervals (log scale)", loc="left")
    axes[1].set_xticks([24, 48, 72])
    axes[1].legend(frameon=False)
    fig.savefig(OUT / "loss.png", dpi=155)
    plt.close(fig)
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11, 4.7), layout="constrained", sharey=True
    )
    names = [
        "legacy",
        "clean",
        "plan",
        "examples",
        "previous",
        "planner-207",
        "planner-901",
        "large",
    ]
    for i, k in enumerate(names):
        data = primary[k]
        categories = ["known", "revisited", "novel"]
        for j, (group, color) in enumerate(zip(categories, [blue, orange, "#327558"])):
            value = sum(r["score"]["exact"] for r in data if r["group"] == group)
            left.barh(
                i + (j - 1) * 0.23,
                value,
                0.19,
                color=color,
                label=group if i == 0 else None,
            )
        paired = stats[k]["pair"]
        lo, hi = [100 * v for v in paired["delta_ci"]]
        right.plot([lo, hi], [i, i], color=blue, lw=2)
        right.scatter([100 * paired["delta"]], [i], s=27, c=blue)
        right.text(106, i, f"{paired['hits']}/48", va="center", ha="left", fontsize=9)
    left.set_title("Exact plans by group (each out of 16)", loc="left")
    left.set_yticks(range(len(names)), names)
    left.set_xticks(range(0, 17, 4))
    left.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    left.invert_yaxis()
    right.axvline(0, color="#687789", linestyle=":", lw=1)
    right.set_xlim(-60, 132)
    right.set_xticks([-50, -25, 0, 25, 50, 75, 100])
    right.set_title("Difference from selected prompt", loc="left")
    right.set_xlabel("Percentage points with 95% tool-pair intervals")
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.2)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.savefig(OUT / "comparison.png", dpi=155)
    plt.close(fig)
