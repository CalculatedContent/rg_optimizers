"""Render test errors and singular-vector occupations for one frozen pilot."""
import csv
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np

INK, GRAY, RULE = "#142B3D", "#4B6376", "#D9E2E9"
STYLE = {
    "svd": ("SVD", "#C65314", "s", 6.8),
    "first": ("First order", "#825B9F", "^", 5.7),
    "ccc": ("CCC singles", "#007581", "o", 4.8),
}


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def plot(folder):
    rows = read(folder / "results.csv")
    occ = read(folder / "occupations.csv")
    dense = next(x for x in rows if x["method"] == "dense")
    dataset = {"mnist": "MNIST", "fashion": "Fashion-MNIST"}[dense["dataset"]]
    baseline = float(dense["error_pct"])
    tail = {(x["method"], x["layers"]): float(x["error_pct"])
            for x in rows if x["primary"].lower() in ("1", "true")}
    mpl.rcParams.update({
        "font.size": 11, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": GRAY, "ytick.color": GRAY, "axes.edgecolor": RULE,
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    })
    fig = plt.figure(figsize=(8.5, 11))
    fig.text(.065, .953, "COUPLED CLUSTER COMPRESSION FOR NEURAL NETWORKS",
             weight="bold", color=STYLE["ccc"][1], size=11)
    fig.text(.064, .903, dataset, weight="bold", size=27)
    fig.text(.935, .905, f"Seed {dense['seed']}   /   10,000 test images", ha="right", color=GRAY)
    keys = [Line2D([], [], color=c, marker=m, ms=s, lw=2, label=t)
            for t, c, m, s in STYLE.values()]
    keys.extend([Line2D([], [], color=GRAY, ls="--", label=f"Dense  {baseline:.2f}%"),
                 Line2D([], [], color=INK, ls=":", label="Tail rank")])
    fig.legend(keys, [x.get_label() for x in keys], ncol=5, loc="center",
               bbox_to_anchor=(.5, .864), frameon=False, columnspacing=1.15, handlelength=1.7)

    for i, layer in enumerate(("FC1", "FC2")):
        pts = [x for x in occ if x["layer"] == layer and x["primary"].lower() in ("1", "true")]
        k = int(pts[0]["rank"])
        x0 = .118 + i * .463
        ax = fig.add_axes([x0, .607, .36, .181])
        bx = fig.add_axes([x0, .320, .36, .181])
        for panel in (ax, bx):
            panel.grid(axis="y", color=RULE, lw=.8)
            panel.set_axisbelow(True)
            panel.tick_params(length=3, pad=5)
        ax.set_title(f"{layer}   /   Slope-MP rank {k}", fontsize=14, weight="bold", pad=12)
        ax.axhline(baseline, color=GRAY, ls="--", lw=1.3)
        ax.axvline(k, color=INK, ls=":", lw=1.4)
        ax.set_xscale("log", base=2)
        for method, (_, color, marker, size) in STYLE.items():
            series = sorted((int(x[f"rank{i+1}"]), float(x["error_pct"])) for x in rows
                            if x["layers"] == layer and x["method"] == method)
            ranks, errs = zip(*series)
            ax.plot(ranks, errs, color=color, marker=marker, ms=size, lw=1.8,
                    mfc=color if method == "ccc" else "white", mew=1.3)
        ticks = np.exp2(np.arange(np.ceil(np.log2(min(ranks))), np.log2(max(ranks)) + .01))
        if len(ticks) > 1:
            ax.set_xticks(ticks[::max(1, int(np.ceil(len(ticks)/6)))])
        else:
            ax.set_xticks([min(ranks), max(ranks)])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_major_locator(MaxNLocator(5, min_n_ticks=3))
        ax.set_xlabel("Retained rank", labelpad=5)
        ax.margins(x=.055, y=.09)
        if ax.get_ylim()[0] < 0:
            ax.set_ylim(bottom=0)
        bulk = sum(float(x["ccc"]) for x in pts if float(x["svd"]) < .5)
        bx.set_title(f"{layer}   /   Bulk occupation {bulk:.3g}", size=12, weight="bold", pad=8)
        bx.set_xscale("log")
        for method in ("svd", "ccc"):
            _, color, marker, _ = STYLE[method]
            bx.scatter([float(x["eigenvalue"]) for x in pts], [float(x[method]) for x in pts],
                       s=27 if method == "svd" else 10, marker=marker, edgecolor=color,
                       facecolor="none" if method == "svd" else color, lw=.8, alpha=.9)
        bx.set_ylim(-.075, 1.075)
        bx.set_yticks([0, .25, .5, .75, 1], ["0", "0.25", "0.5", "0.75", "1"])
        bx.set_xlabel("Eigenvalue  σ²", labelpad=4)
        if not i:
            ax.set_ylabel("Test error (%)")
            bx.set_ylabel("Occupation")

    fig.text(.065, .219, "Test error at the Slope-MP ranks", weight="bold", size=15)
    columns = [(.54, "FC1", "FC1 only"), (.734, "FC2", "FC2 only"), (.933, "both", "Both")]
    for xpos, _, title in columns:
        fig.text(xpos, .182, title, ha="right", weight="bold")
    for j, (method, (label, color, _, _)) in enumerate(STYLE.items()):
        y = .151 - j * .031
        fig.add_artist(Line2D([.065, .935], [y+.020, y+.020], color=RULE, lw=.8))
        fig.text(.065, y, label, color=color, weight="bold")
        for xpos, case, _ in columns:
            fig.text(xpos, y, f"{tail[method, case]:.2f}%", ha="right", weight="bold" if j == 2 else "normal")
    fig.text(.065, .052, "“Both” combines independently selected factors. FC3 stays dense.", color=GRAY)
    fig.text(.065, .031, "Bulk occupation sums the CCC occupations outside the Slope-MP tail.", color=GRAY)
    fig.savefig(folder / "curves.png", dpi=200)
    fig.savefig(folder / "curves.pdf")
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
