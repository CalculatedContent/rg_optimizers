"""Plot matrix counts at each optimizer's minimum-mean-perplexity checkpoint."""
import argparse
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
SEEDS = range(1340, 1345)
ARMS = {"sgdm": ("SGDM", 33000), "native": ("Native AdamW", 20000),
        "modified": ("Modified AdamW", 20000)}
COLORS = ("#176977", "#93461B")
INK = "#172F3B"


def measure(rows, arm, step):
    fits = {s: {} for s in SEEDS}
    ppl = {}
    for row in rows:
        if (row["arm"], row["mode"], int(row["step"])) != (arm, "strict_six", step):
            continue
        seed, matrix = int(row["seed"]), row["layer"]
        removed, raw = int(row["actual_removed"]), float(row["raw_alpha"])
        if matrix in fits[seed] or not 0 <= removed <= 6 or row["status"] != "success":
            raise ValueError(f"Unexpected strict-six result for {arm}, {seed}, {matrix}")
        fits[seed][matrix] = removed > 0, removed > 0 and raw > 6
        value = float(row["test_ppl"])
        if ppl.setdefault(seed, value) != value:
            raise ValueError(f"Inconsistent perplexity for {arm}, {seed}")
    matrices = set(fits[SEEDS[0]])
    if len(matrices) != 18 or any(set(fits[s]) != matrices for s in SEEDS):
        raise ValueError(f"Expected the same 18 matrices in every seed for {arm}")
    rules = []
    for rule in range(2):
        changed = [{layer for layer, flags in fits[s].items() if flags[rule]} for s in SEEDS]
        counts = [len(layers) for layers in changed]
        rules.append(counts + [len(set.union(*changed)), len(set.intersection(*changed))])
    return rules, mean(ppl.values())


def draw(optimizer, step, rules, perplexity):
    fig, ax = plt.subplots(figsize=(6.15, 7.95))
    fig.subplots_adjust(left=.21, right=.945, top=.765, bottom=.15)
    fig.text(.052, .947, optimizer, fontsize=29, weight="bold", color=INK)
    fig.text(.052, .895, "Matrices changed by clipping", fontsize=22, color=INK)
    fig.text(.052, .852, f"{step:,} updates  ·  Mean test perplexity {perplexity:.3f}",
             fontsize=13.1, color="#405563")
    for x, label, color in zip([.054, .505], ["Test every matrix", "Test only raw α > 6"], COLORS):
        fig.add_artist(Rectangle((x, .805), .03, .011, transform=fig.transFigure,
                                 facecolor=color, edgecolor="none"))
        fig.text(x + .043, .801, label, fontsize=13.4, weight="semibold", color=INK)

    centers = [7.2, 6.21, 5.22, 4.23, 3.24, 1.38, .39]
    for row_y, label in zip(centers, [str(s) for s in SEEDS] + ["At least one", "All five"]):
        ax.text(-.035, row_y, label, transform=ax.get_yaxis_transform(), ha="right",
                va="center", fontsize=12.7, color=INK)
    for title, y in [("By seed", 7.87), ("Across seeds", 2.03)]:
        ax.text(-.215, y, title, transform=ax.get_yaxis_transform(), va="center",
                fontsize=13.5, weight="bold", color=INK)
    for offset, counts, color in zip([.174, -.174], rules, COLORS):
        for y, n in zip(centers, counts):
            ax.barh(y + offset, n, height=.228, color=color, zorder=2)
            ax.text(n + .2, y + offset, str(n), va="center", fontsize=12.3,
                    weight="bold", color=color)
    ax.set(xlim=(0, 18.4), ylim=(-.28, 8.19), xticks=range(0, 19, 3), yticks=[])
    ax.tick_params(axis="x", length=0, pad=7, labelsize=12.5, colors="#405563")
    ax.grid(axis="x", color="#DFE6E7", linewidth=.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("Changed matrices (out of 18)", fontsize=13.4, labelpad=8, color=INK)
    fig.text(.052, .03, "Lowest mean test perplexity in the 20k–100k window.\n"
             "Clipping removes one to six eigenvalues from each changed fit.", fontsize=11.6, color="#405563", linespacing=1.35)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE.parent / "results" / "layer_fits.csv")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    with args.input.open(newline="") as source:
        rows = list(csv.DictReader(source))
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    with PdfPages(args.output / "Shakespeare_matrix_counts.pdf",
                  metadata={"Title": "Shakespeare matrix counts at minimum perplexity",
                            "CreationDate": None, "ModDate": None}) as pdf:
        for arm, (name, step) in ARMS.items():
            counts, perplexity = measure(rows, arm, step)
            fig = draw(name, step, counts, perplexity)
            fig.savefig(args.output / f"Shakespeare_{arm}_matrix_counts.png", dpi=210)
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    main()
