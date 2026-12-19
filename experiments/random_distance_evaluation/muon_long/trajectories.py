"""Plot long Muon runs using only recorded PPL and matched matrix fits."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, NullLocator
import numpy as np

INK, BLUE, ORANGE, GREEN = "#19324B", "#245EAB", "#C14F0C", "#00816E"
METHODS = [("lookup", BLUE, "o", "Universal lookup"), ("slope", ORANGE, "s", "Slope MP")]
GROUPS = [("Q", "K", "V", "O"), ("up", "down")]


def make(df, outpath):
    long = df[(df.panel == "long") & (df.role != "QKV")].copy()
    long[["val_ppl", "lookup", "slope"]] = long[["val_ppl", "lookup", "slope"]].astype(
        float).replace([np.inf, -np.inf], np.nan)
    arms = list(long.groupby("arm", sort=True))
    log = bool(arms) and all(0 < g.step.min() < g.final_step.iloc[0] / 5 for _, g in arms)
    n = max(1, len(arms))
    height = 3.2 + 1.9 * n
    with plt.rc_context({"font.size": 9, "text.color": INK, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False,
                         "axes.edgecolor": "#CED8E3", "xtick.color": INK, "ytick.color": INK}):
        fig, axes = plt.subplots(n, 3, squeeze=False, figsize=(14, height))
        fig.subplots_adjust(left=.16, right=.97, top=1-1.8/height, bottom=1.22/height,
                            wspace=.20, hspace=.42)
        fig.text(.034, 1-.46/height, "Shakespeare    /    Long Muon runs", weight="bold", fontsize=20)
        fig.text(.034, 1-.81/height, "Each row tracks one run from its first saved training checkpoint through the final weights.", fontsize=11)
        legend = [Line2D([], [], color=color, marker=marker, lw=1.5, ms=5, label=label)
                  for _, color, marker, label in METHODS]
        legend.extend([Line2D([], [], color=INK, marker=".", label="Recorded perplexity"),
                       Line2D([], [], marker="o", color=GREEN, mfc="none", ls="none", label="Within 5% of minimum PPL"),
                       Line2D([], [], color=GREEN, ls="--", label="Minimum PPL step"),
                       Line2D([], [], color=INK, ls=":", label="Final weights")])
        fig.legend(handles=legend, loc="center left", bbox_to_anchor=(.026, 1-1.16/height),
                   ncol=6, frameon=False, fontsize=10)
        for ax, title in zip(axes[0], ["Validation perplexity", "Median α   /   Q, K, V, O", "Median α   /   MLP up and down"]):
            ax.set_title(title, loc="left", pad=10, fontsize=12, color=INK, weight="bold")
        if not arms:
            fig.text(.5, .5, "No long-run checkpoints", ha="center")
            for ax in axes.flat:
                ax.set_axis_off()
        for row, (arm, g) in zip(axes, arms):
            steps = g.drop_duplicates("step").sort_values("step").set_index("step")
            best, end = int(g.best_step.iloc[0]), int(g.final_step.iloc[0])
            start = int(steps.index.min())
            for ax in row:
                if log:
                    ax.set_xscale("log")
                    ax.set_xlim(start / 1.1, end * 1.1)
                    ticks = np.geomspace(start, end, 4).round().astype(int)
                    if start == 5000 and end > 200000:
                        ticks = [start, 20000, 100000, end]
                    ax.set_xticks(ticks, [f"{x:,}" for x in ticks])
                    ax.xaxis.set_minor_locator(NullLocator())
                else:
                    ax.set_xlim(start - .03*max(end-start, 1), end + .03*max(end-start, 1))
                    ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))
                ax.grid(axis="y", color="#E3EAF0", lw=.7)
                ax.yaxis.set_major_locator(MaxNLocator(4))
                ax.tick_params(length=0, pad=5)
                ax.axvline(best, color=GREEN, ls="--", lw=1, zorder=1)
                ax.axvline(end, color=INK, ls=":", lw=1, zorder=1)
            pos = row[0].get_position()
            y = pos.y0 + pos.height * .62
            fig.text(.034, y, str(arm), fontsize=12, weight="bold")
            fig.text(.034, y-.23/height, f"Best at {best:,}", color=GREEN)
            fig.text(.034, y-.43/height, f"End at {end:,}")
            row[0].plot(steps.index, steps.val_ppl, color=INK, marker=".", ms=4, lw=1.2)
            close = steps[steps.near_best & steps.val_ppl.notna()]
            row[0].scatter(close.index, close.val_ppl, s=28, facecolors="none", edgecolors=GREEN, zorder=3)
            paired = g.dropna(subset=["lookup", "slope"])
            limits = []
            for ax, roles in zip(row[1:], GROUPS):
                fits = paired[paired.role.isin(roles)].groupby("step")
                meds = fits[["lookup", "slope"]].median().reindex(steps.index)
                for key, color, marker, _ in METHODS:
                    ax.plot(meds.index, meds[key], color=color, marker=marker, ms=2.7, lw=1.2)
                if not meds.notna().any().any():
                    ax.text(.5, .5, "No paired estimates", ha="center", transform=ax.transAxes)
                    ax.set_yticks([])
                else:
                    limits.append(ax.get_ylim())
            for ax in row[1:]:
                if limits:
                    ax.set_ylim(min(x[0] for x in limits), max(x[1] for x in limits))
        fig.text(.56, .68/height, "Training step" + ("   ·   logarithmic scale" if log else ""),
                 ha="center", fontsize=11, weight="bold")
        fig.text(.034, .39/height, "Perplexity stops at the last recorded evaluation in the sample. Each median uses only matrices with both estimates at that step. Coverage can change over time.", fontsize=9)
        fig.text(.034, .18/height, "The two α panels share a scale within each row. Lines connect observations from the same seed. Agreement does not establish the true α.", fontsize=9)
        fig.savefig(outpath / "trajectories.pdf")
        plt.close(fig)
