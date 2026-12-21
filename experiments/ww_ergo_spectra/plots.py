"""Reproducible ERGO figures. All inputs are matrix-level observations."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


INK = "#10293e"
MUTED = "#455d6d"
GRID = "#dbe5eb"
RED = "#c63c36"
BLUE = "#125eb6"
MISSING = "#c6ccd2"
METHODS = (("mle_alpha", "MLE", RED, "o"), ("slope_alpha", "Slope_MP", BLUE, "s"))


def _page(index, title, note):
    fig = plt.figure(figsize=(12, 11))
    fig.text(.068, .959, "ERGO    /    WEIGHTWATCHER", color=BLUE, size=11, weight="bold")
    fig.text(.95, .959, f"{index:02d}", color=MUTED, ha="right", size=11)
    fig.text(.068, .913, title, color=INK, size=24, weight="bold")
    fig.text(.068, .882, note, color=MUTED, size=11)
    return fig


def _legend(fig):
    handles = [Line2D([], [], color=c, marker=m, markersize=5, lw=1.5, label=label)
               for _, label, c, m in METHODS]
    handles.append(Line2D([], [], color=MUTED, ls="--", lw=1, label="α = 2 reference"))
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(.058, .85),
               ncol=3, frameon=False, fontsize=11)


def _style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=.7)
    ax.tick_params(colors=MUTED, length=2.5, labelsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    for edge in ("left", "bottom"):
        ax.spines[edge].set_color(GRID)


def _series(ax, frame, role, title):
    """Leave gaps in a curve if a block has no valid estimate."""
    _style(ax)
    section = frame.loc[frame.role == role]
    blocks = np.arange(1 if role in ("ed", "eu", "sd", "su", "gate", "norm") else 0, 64)
    experts = role in ("ed", "eu")
    expected = len(blocks) * (256 if experts else 1)
    ax.axhline(2, ls="--", lw=1, color=MUTED)
    for i, (field, _, color, marker) in enumerate(METHODS):
        grouped = section.groupby("block")[field]
        ys = grouped.median().reindex(blocks)
        if experts and len(section):
            low, high = [grouped.quantile(q).reindex(blocks) for q in (.1, .9)]
            ax.fill_between(blocks, low.to_numpy(), high.to_numpy(), color=color, alpha=.14, lw=0)
        ax.plot(blocks, ys, marker=marker, ms=2.9, color=color, lw=1.2, alpha=.92)
        ax.text(.76 + .24*i, 1.065, f"{section[field].count():,}/{expected:,}",
                transform=ax.transAxes, ha="right", color=color, fontsize=9)
    ax.set_title(title, loc="left", fontsize=12, pad=10, weight="bold", color=INK)
    ax.set(xlim=(-1, 64), xticks=[0, 8, 16, 24, 32, 40, 48, 56, 63], ylabel="α")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    if not section[["mle_alpha", "slope_alpha"]].notna().any().any():
        ax.text(.5, .66, "No valid fits", ha="center", transform=ax.transAxes, color=MUTED)


def _single(ax, data):
    ax.axis("off")
    ax.text(0, 1.07, "Vocabulary and dense weights", transform=ax.transAxes,
            size=12, color=INK, weight="bold")
    for col, label, color in [(0, "Matrix", MUTED), (.7, "MLE α", RED), (.98, "Slope_MP α", BLUE)]:
        ax.text(col, .88, label, weight="bold", color=color, ha="right" if col else "left")
    for i, (role, name) in enumerate([("emb", "Token embeddings"), ("head", "Output head"),
                                     ("dd", "Block 0 · down"), ("du", "Block 0 · up")]):
        y = .69 - .18 * i
        ax.axhline(y + .118, color=GRID, lw=.8)
        ax.text(0, y, name)
        for j, (field, _, color, _) in enumerate(METHODS):
            x = data.loc[data.role == role, field].dropna()
            ax.text(.7 + .28*j, y, f"{x.iloc[0]:.3f}" if len(x) else "—", color=color, ha="right")
    ax.set(xlim=(0, 1), ylim=(0, 1))


def _heatmaps(data):
    fig = _page(3, "Slope_MP α for every routed expert",
                "Each cell is one projection. Gray marks missing or unsuccessful fits. The color scale centers on α = 2.")
    cmap = LinearSegmentedColormap.from_list("ergo", ["#752448", "#e67f5d", "#fff8dc", "#49acae", "#133b76"])
    cmap.set_bad(MISSING)
    norm = TwoSlopeNorm(vmin=1, vcenter=2, vmax=6.5)
    for y, role, title in [(.533, "ed", "Down projection"), (.147, "eu", "Up projection")]:
        ax = fig.add_axes([.08, y, .864, .278])
        sub = data.loc[data.role == role]
        grid = sub.pivot(index="block", columns="expert", values="slope_alpha").reindex(
            index=range(1, 64), columns=range(256)).to_numpy(dtype=float)
        assert grid.shape == (63, 256)
        im = ax.imshow(grid, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest",
                       extent=(-.5, 255.5, 63.5, .5))
        ax.set_title(title, loc="left", color=INK, weight="bold", fontsize=13, pad=10)
        ax.text(1, 1.045, f"{np.isfinite(grid).sum():,} / 16,128 fitted",
                transform=ax.transAxes, ha="right", color=MUTED)
        ax.set(xlabel="Expert index", ylabel="Block", xticks=[*range(0, 255, 16), 255],
               yticks=[1, 8, 16, 24, 32, 40, 48, 56, 63])
        ax.tick_params(labelsize=9, length=2.5)
        for edge in ax.spines.values():
            edge.set_color(GRID)
    cb = fig.colorbar(im, cax=fig.add_axes([.18, .058, .64, .014]), orientation="horizontal",
                      ticks=[1, 1.25, 1.5, 1.75, 2, 3, 4, 5, 6.5], extend="both")
    cb.outline.set_visible(False)
    cb.set_label("Slope_MP α")
    return fig


def _traps(data):
    obs = data.loc[(data.kind == "weight") & data.num_traps.notna()]
    if obs.empty:
        return None
    fig = _page(4, "Correlation traps and fitted exponents",
                f"{len(obs):,} weights with a trap count. Each point pairs a fit with the count on the same matrix. Points can overlap.")
    panels = fig.subplots(3, 2)
    fig.subplots_adjust(left=.085, right=.947, top=.81, bottom=.10, wspace=.22, hspace=.56)
    peak = int(obs.num_traps.max())
    ticks = sorted({0, 1, *[k for k in [2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000] if k <= peak]})
    if peak >= ticks[-1] * 1.5:
        ticks.append(peak)
    if len(ticks) > 8:
        ticks = [*ticks[:-1:2], ticks[-1]]
    for row, (subset, label) in enumerate([(obs.role == "ed", "Routed down"), (obs.role == "eu", "Routed up"),
                                           (~obs.role.isin(["ed", "eu"]), "Other weights")]):
        for col, (field, method, color, _) in enumerate(METHODS):
            ax = panels[row, col]
            _style(ax)
            pair = obs.loc[subset & obs[field].notna()]
            ax.set_yscale("symlog", linthresh=1)
            ax.axvline(2, color=MUTED, ls="--", lw=1)
            positive = pair.num_traps > 0
            for points, c, opacity in [(pair[~positive], "#8b99aa", .3), (pair[positive], color, .65)]:
                ax.scatter(points[field], points.num_traps, s=12, c=c, alpha=opacity,
                           linewidths=0, rasterized=True)
            ax.set(yticks=ticks, yticklabels=[str(n) for n in ticks], ylabel="Trap count",
                   ylim=(-.15, max(1.2, peak * 1.4)), xlabel=method + " α")
            ax.set_title(f"{label}  ·  {positive.sum():,} of {len(pair):,} pairs with traps",
                         loc="left", fontsize=11, pad=9, weight="bold", color=color)
    fig.text(.068, .032, "The vertical scale is logarithmic above one trap. Split K/Q/V checks and scale tables are excluded.",
             color=MUTED, fontsize=10)
    return fig


def draw(df, out):
    """Save the overview PNG and full PDF, including traps only where measured."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data = df.copy()
    if "num_traps" not in data:
        data["num_traps"] = np.nan
    for c in ["block", "expert", "mle_alpha", "slope_alpha", "num_traps"]:
        data[c] = pd.to_numeric(data[c], errors="coerce").astype(float)
        data.loc[~np.isfinite(data[c]) | (data[c] < 0), c] = np.nan
    for c in ("mle_alpha", "slope_alpha"):
        data.loc[data[c] == 0, c] = np.nan
    pages = [
        ("Attention and routed experts", "K, Q and V are slices of each fused QKV matrix. Expert lines show medians and bands span the 10th to 90th percentiles.",
         [("K", "Key"), ("Q", "Query"), ("V", "Value"), ("QKV", "Fused QKV"),
          ("ed", "Routed down"), ("eu", "Routed up")]),
        ("Output, routers and shared weights", "Block 0 has a dense feed-forward network. Blocks 1–63 have a router and shared projections.",
         [("O", "Attention output"), ("gate", "Router"), ("sd", "Shared down"), ("su", "Shared up"),
          ("norm", "Scale table¹"), (None, None)])]
    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "axes.labelcolor": INK,
                         "text.color": INK, "figure.facecolor": "white", "pdf.fonttype": 42}), \
            PdfPages(out / "ERGO_Alpha.pdf") as pdf:
        for i, (title, note, roles) in enumerate(pages, 1):
            fig = _page(i, title, note)
            _legend(fig)
            panels = fig.subplots(3, 2)
            fig.subplots_adjust(left=.08, right=.95, top=.79, bottom=.11, wspace=.21, hspace=.50)
            for ax, (role, name) in zip(panels.flat, roles):
                if role is None:
                    _single(ax, data)
                else:
                    _series(ax, data, role, name)
            fig.text(.068, .04, "Horizontal axis shows block index. Colored counts give valid fits / expected matrices. Missing fits leave gaps.",
                     color=MUTED, fontsize=10)
            if i == 2:
                fig.text(.068, .019, "¹ Scale tables are normalization parameters. They are tracked separately from weight matrices.",
                         color=MUTED, fontsize=10)
            if i == 1:
                fig.savefig(out / "ERGO_Alpha.png", dpi=180)
            pdf.savefig(fig)
            plt.close(fig)
        for page in (_heatmaps(data), _traps(data)):
            if page is not None:
                pdf.savefig(page, dpi=175)
                plt.close(page)
