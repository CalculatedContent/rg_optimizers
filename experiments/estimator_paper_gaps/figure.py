"""Appendix figure for paired empirical exponent recovery."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


METHODS = ("WWFit", "KS10", "CutoffMLE", "SlopeMP")
LABELS = ("WWFit", "KS10", "MLE at MP cutoff", "Slope MP")
STYLE = (("#45556a", "o"), ("#bd641c", "^"), ("#8164a7", "s"), ("#00786d", "D"))
PAIRS = ("2:2", "3:3", "1.8:2.2", "2:3", "3:4")
CAPTION = (
    "Recovery of planted exponent differences. Columns compare a single MP bulk "
    "and a distorted bulk. Each pair lists the generating exponents for A and B. "
    "Their tail onsets are 0.25 and 1.6 times the reference bulk edge, respectively. "
    "The first two pairs have equal exponents. Top panels show the mean estimated "
    "difference (B minus A) with paired 95% confidence intervals where available. "
    "Dashed lines mark the planted differences. Middle panels show mean absolute "
    "error in the difference, so errors of opposite sign cannot cancel. "
    "Bottom panels give usable pairs over attempted pairs for each estimator. "
    "Darker shading indicates higher coverage. Missing estimates are omitted."
)


def draw(summary, out):
    """Save a two-column figure and caption. Restrict to the two MP regimes."""
    out.mkdir(parents=True, exist_ok=True)
    regimes = ("single", "distorted")
    rows = summary.loc[summary.regime.isin(regimes) & summary.pair.isin(PAIRS)]
    grid = pd.MultiIndex.from_product([regimes, METHODS, PAIRS])
    table = rows.set_index(["regime", "method", "pair"]).reindex(grid)
    x = np.arange(len(PAIRS))
    truth = np.array([float(b) - float(a) for a, b in (p.split(":") for p in PAIRS)])
    ink = "#182d41"
    with plt.rc_context({"font.size": 9, "font.family": "DejaVu Sans",
                         "pdf.fonttype": 42, "text.color": ink,
                         "xtick.color": ink, "ytick.color": ink, "axes.labelcolor": ink}):
        fig, axes = plt.subplots(3, 2, figsize=(8.6, 5.8), sharex=True, sharey="row",
                                 gridspec_kw={"height_ratios": [2.3, 1.55, 1.34]})
        fig.subplots_adjust(left=.165, right=.99, top=.85, bottom=.115, wspace=.16, hspace=.17)
        handles = [Line2D([], [], marker=m, color=c, ls="", ms=6, label=l)
                   for (c, m), l in zip(STYLE, LABELS)]
        handles.append(Line2D([], [], color=ink, ls="--", lw=1.2, label="Planted gap"))
        fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False,
                   handletextpad=.4, columnspacing=1.6, bbox_to_anchor=(.53, .993))
        for j, regime in enumerate(regimes):
            top, mid, cov = axes[:, j]
            top.set_title(("A   Single MP bulk", "B   Distorted bulk")[j],
                          loc="left", weight="bold", fontsize=11, pad=9, color=ink)
            for ax in (top, mid, cov):
                ax.set_xlim(-.5, 4.5)
                ax.spines[:].set_visible(False)
                ax.tick_params(length=0, pad=4)
                ax.axvline(1.5, color="#92a2b0", linewidth=.85, zorder=1)
            for ax in (top, mid):
                ax.axvspan(-.5, 1.5, color="#f1f5f8", zorder=-2)
                ax.grid(axis="y", color="#dce4ea", lw=.65, zorder=0)
                ax.set_axisbelow(True)
                ax.locator_params(axis="y", nbins=5, min_n_ticks=3)
                ax.margins(y=.10)
            top.hlines(truth, x - .45, x + .45, lw=1.25, color=ink, ls="--", zorder=2)
            for i, (name, (color, marker)) in enumerate(zip(METHODS, STYLE)):
                group = table.loc[[(regime, name, p) for p in PAIRS]]
                y, lo, hi, err, n, attempts = group[
                    ["mean_gap", "lo", "hi", "mae", "n", "attempts"]
                ].to_numpy(dtype=float, na_value=np.nan).T
                pos = x + (i - 1.5) * .205
                valid = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
                top.vlines(pos[valid], lo[valid], hi[valid], color=color, lw=1.25, zorder=3)
                for ax, values in ((top, y), (mid, err)):
                    ax.scatter(pos, values, s=24, color=color, marker=marker,
                               linewidth=.4, edgecolor="white", zorder=4)
                for k, (count, total) in enumerate(zip(n, attempts)):
                    known = np.isfinite(count) and np.isfinite(total) and total > 0
                    if known:
                        cov.add_patch(Rectangle((k-.49, i-.48), .98, .96,
                                                color="#178976", alpha=.32 * count/total, lw=0))
                    label = f"{count:.0f}/{total:.0f}" if known else "–"
                    cov.text(k, i, label, ha="center", va="center",
                             fontsize=min(7.7, 70 / len(label)))
            cov.set_ylim(3.5, -.5)
            cov.set_yticks(np.arange(4), LABELS, fontsize=8.2)
            cov.set_xticks(x, [p.replace(":", ", ") for p in PAIRS], fontsize=8.5)
            cov.set_xlabel(r"Planted exponents $(\alpha_A,\,\alpha_B)$", labelpad=6)
        axes[1, 0].set_ylim(bottom=-.045 * axes[1, 0].get_ylim()[1])
        for ax, label in zip(axes[:, 0], ("Mean gap", "Absolute error", "Coverage")):
            ax.set_ylabel(label, weight="bold")
            ax.yaxis.set_label_coords(-.34, .5)
        for extension in ("pdf", "png"):
            fig.savefig(out / f"gaps.{extension}", dpi=300, facecolor="white", bbox_inches="tight")
        plt.close(fig)
    (out / "caption.txt").write_text(CAPTION + "\n", encoding="utf-8")
