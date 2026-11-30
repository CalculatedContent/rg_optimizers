"""Draw the paired Shakespeare optimizer panels from five-seed checkpoint data."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STEPS = [20000, 40000, 60000, 80000, 100000]
ARMS = {"native": "Standard AdamW", "modified": "Corrected AdamW"}
FITS = {"off": ("Original fit", "#355e80", "o"),
        "strict_six": ("All matrices eligible for refit", "#b45a21", "s")}


def export_data(archive, output):
    """Select the two rules at the checkpoints directly available for both arms."""
    saved = pd.read_csv(archive)
    mask = (saved.arm.isin(ARMS) & saved["mode"].isin(FITS)
            & saved.step.isin(STEPS))
    records = saved.loc[mask, ["arm", "mode", "seed", "step", "alpha", "test_loss"]]
    records.sort_values(["arm", "mode", "step", "seed"]).to_csv(output, index=False, float_format="%.12g")


def summarize(records):
    keys = ["arm", "mode", "seed", "step"]
    expected = pd.MultiIndex.from_product(
        [ARMS.keys(), FITS.keys(), range(1340, 1345), STEPS], names=keys)
    actual = records.set_index(keys).sort_index()
    if not actual.index.is_unique or not actual.index.equals(expected.sort_values()):
        raise ValueError("Expected both rules for each of five seeds, checkpoints and optimizers.")
    loss = actual.test_loss.unstack("mode")
    np.testing.assert_allclose(loss["off"], loss["strict_six"], rtol=0, atol=1e-10)
    records = records.assign(test_ppl=np.exp(records.test_loss))
    by_checkpoint = records.groupby(["arm", "mode", "step"])[["alpha", "test_ppl"]]
    return by_checkpoint.mean().join(by_checkpoint.sem(), rsuffix="_sem").reset_index()


def draw(means, path, ci95=False):
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "mathtext.fontset": "dejavusans", "axes.linewidth": 0.55,
                         "axes.labelcolor": "#20303b", "xtick.color": "#475763",
                         "ytick.color": "#475763"})
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=.09, right=.986, bottom=.27, top=.82, wspace=.12)
    # t_0.975 with four degrees of freedom, if 95% pointwise bars are requested.
    multiplier = 2.776445105 if ci95 else 1.0

    for ax, (arm, title) in zip(axes, ARMS.items()):
        ax.set_title(title, loc="left", fontsize=10.4, color="#20303b", fontweight="bold", pad=6)
        ax.axvline(2, color="#81909a", lw=.75, linestyle=(0, (3.2, 2.8)), zorder=0)
        for mode, (_, color, marker) in FITS.items():
            rows = means[(means.arm == arm) & (means["mode"] == mode)].sort_values("step")
            ax.errorbar(rows.alpha, rows.test_ppl, xerr=multiplier*rows.alpha_sem,
                        yerr=multiplier*rows.test_ppl_sem, fmt=marker+"-", ms=3.1,
                        mew=.65, markeredgecolor=color, mfc="white", color=color,
                        lw=1.0, elinewidth=.67, capsize=1.5, capthick=.65, zorder=2)
            first = rows.iloc[0]
            ax.plot(first.alpha, first.test_ppl, marker=marker, ms=4.0, mfc=color,
                    mec=color, mew=.6, zorder=3)
            if mode == "off":
                last = rows.iloc[-1]
                for point, label in ((first, "20k"), (last, "100k")):
                    ax.annotate(label, (point.alpha, point.test_ppl), xytext=(-2, 5.8),
                                textcoords="offset points", ha="right",
                                color=color, fontsize=6.9)
        ax.set_xlim(1.62, 3.1 if not ci95 else 3.15)
        ax.set_ylim(4.90, 6.70)
        ax.set_xticks([1.75, 2.0, 2.25, 2.5, 2.75, 3.0],
                      ["1.75", "2", "2.25", "2.5", "2.75", "3"])
        ax.set_yticks([5.0, 5.5, 6.0, 6.5])
        ax.grid(axis="y", color="#dbe1e4", lw=.48)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        for edge in ("bottom", "left"):
            ax.spines[edge].set_color("#9aa7ad")
        ax.tick_params(axis="both", length=2.3, width=.55, labelsize=7.5, pad=2.5)
    axes[0].set_ylabel("Test perplexity", fontsize=8.8, labelpad=4)
    fig.supxlabel(r"Relative-tail weighted mean $\bar\alpha_{\mathrm{w}}$", x=.53, y=.10, fontsize=8.8)
    handles = [Line2D([0], [0], color=color, marker=marker, markerfacecolor="white",
                      lw=1, ms=3.2, markeredgewidth=.7, label=label)
               for label, color, marker in FITS.values()]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               columnspacing=1.5, handlelength=1.65, handletextpad=.45, fontsize=7.7,
               bbox_to_anchor=(.53,-.015))
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Re-extract seed measurements from archived seed_curves.csv.")
    parser.add_argument("--ci95", action="store_true", help="Show pointwise 95% t intervals instead of one seed SEM.")
    parser.add_argument("--output", type=Path, default=HERE / "adamw_comparison.pdf")
    args = parser.parse_args()
    data = HERE / "adamw_checkpoint_seeds.csv"
    if args.source is not None:
        export_data(args.source, data)
    rows = summarize(pd.read_csv(data))
    rows.to_csv(HERE / "adamw_checkpoint_means.csv", index=False, float_format="%.12g")
    draw(rows, args.output, args.ci95)


if __name__ == "__main__":
    main()
