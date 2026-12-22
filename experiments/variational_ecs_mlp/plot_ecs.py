"""Plot the ECS sweep from combined/ranks.csv and combined/occupations.csv.

Run with Python 3, Matplotlib, NumPy and pandas. Outputs are PNGs in the
current directory. Joint compression gets its own figure when matched joint
and joint_svd observations are present.
"""
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator
import numpy as np
import pandas as pd


ROOT = Path("combined")
RANK = 16
CONTROL = None
DATASETS = ("MNIST", "Fashion")
LAYERS = ("FC1", "FC2")
TITLES = {"MNIST": "MNIST", "Fashion": "Fashion-MNIST"}
BLUE, ORANGE = "#124D94", "#CC5705"
INK, NOTE, GRID = "#142943", "#40566B", "#DBE4ED"
STYLES = {
    # label, color, marker, line, width, draw priority
    "rotate": ("Rotated", BLUE, "o", "-", 2.7, 8),
    "svd": ("SVD", ORANGE, "s", "-", 2.25, 7),
    "activation": ("Activation-aware", "#168070", "^", (0, (5, 2.1)), 1.85, 5),
    "block": ("No crossing", "#884F99", "D", (0, (3, 1.5)), 1.85, 6),
    "entropy": ("Low entropy", "#936D29", "v", (0, (1.2, 1.9)), 1.85, 4),
    "dense": ("Full model", "#52606F", None, (0, (6, 3)), 1.85, 3),
}
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 13,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.labelcolor": INK,
    "axes.edgecolor": "#A7B5C3",
    "axes.linewidth": 0.95,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelsize": 15,
    "axes.labelpad": 8,
    "axes.axisbelow": True,
    "xtick.color": NOTE,
    "ytick.color": NOTE,
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "xtick.major.pad": 5,
    "ytick.major.pad": 5,
    "text.color": INK,
    "savefig.dpi": 220,
})


def load(name):
    df = pd.read_csv(ROOT / name)
    df["dataset"] = df["dataset"].replace({"Fashion-MNIST": "Fashion"})
    df["method"] = df["method"].str.lower().str.strip()
    df["layer"] = df["layer"].str.upper().str.strip()
    return df


def figure(title, subtitle, handles, nrows=2, ncols=2, legend_cols=3):
    height = (10.4 if nrows == 2 else 6.65)
    width = 11.8 if ncols == 2 else 7.9
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height), squeeze=False)
    # Keep all vertical offsets in inches so one- and two-row plots match.
    fig.subplots_adjust(left=1.02 / width, right=1 - 0.32 / width,
                        top=1 - (2.43 if len(handles) > legend_cols else 2.05) / height,
                        bottom=0.86 / height, hspace=0.43, wspace=0.25)
    fig.text(0.5, 1 - 0.17 / height, title, ha="center", va="top",
             fontsize=23.5, fontweight="bold")
    fig.text(0.5, 1 - 0.65 / height, subtitle, ha="center",
             va="top", fontsize=13.5, color=NOTE)
    fig.legend(handles=handles, ncol=min(len(handles), legend_cols), frameon=False,
               loc="upper center", bbox_to_anchor=(0.5, 1 - 1.06 / height),
               handlelength=2.3, handletextpad=0.58, columnspacing=1.35 if len(handles)==5 else 1.9,
               borderaxespad=0, labelspacing=0.63, fontsize=12.1 if len(handles)==5 else 13.1)
    for ax in axes.flat:
        ax.grid(axis="y", color=GRID, linewidth=0.95)
        ax.grid(axis="x", color=GRID, linewidth=0.75, alpha=0.56)
    return fig, axes


def save(fig, filename):
    fig.savefig(filename, facecolor="white")
    plt.close(fig)
    print(f"Wrote {filename}")


def panel_title(ax, dataset, layer=None):
    title = TITLES[dataset] + (f"  ·  {layer}" if layer else "")
    ax.set_title(title, loc="left", fontsize=16, fontweight="bold", pad=10, color=INK)


def seed_label(data, keys):
    counts = data.groupby(keys)["seed"].nunique()
    nmin, nmax = counts.min(), counts.max()
    number = str(nmax) if nmin == nmax else f"{nmin}–{nmax}"
    return number + (" seed" if nmax == 1 else " seeds")


def line_style(key):
    label, color, marker, ls, width, z = STYLES[key]
    return dict(label=label, color=color, linewidth=width, marker=marker,
                linestyle=ls, markersize=6.5 if key == "svd" else 5.2,
                markeredgewidth=1.35 if key == "svd" else 0.7,
                markeredgecolor=color if key != "rotate" else "white",
                markerfacecolor="white" if key != "rotate" else color, zorder=z)


def nice_ticks(lo, hi):
    # Use readable percentages instead of powers of ten for log error axes.
    if hi / lo < 2.2:
        ticks = MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi)
    else:
        base = [1, 2, 5] if hi / lo >= 14 else [1, 1.5, 2, 3, 4, 5, 7]
        ticks = np.array([v * 10.0**i for i in range(int(np.floor(np.log10(lo))),
                                                   1 + int(np.ceil(np.log10(hi))))
                          for v in base])
    ticks = ticks[(ticks >= lo) & (ticks <= hi)]
    return ticks[::2] if len(ticks) > 7 else ticks


def configure_error_axis(ax, limits, log_y):
    low, high = limits
    if log_y:
        factor = max(1.03, (high / low)**0.084)
        lo, hi = low / factor, high * factor
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(FixedLocator(nice_ticks(lo, hi)))
    else:
        pad = max(0.1, (high - low) * 0.085)
        lo, hi = max(0, low - pad), high + pad
        ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.set_ylim(lo, hi)
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))


def error_panel(ax, data, methods):
    # Each seed gets one vote, even if joint results appear under two layers.
    dense = data.groupby("seed")["dense_error_pct"].mean()
    baseline = dense.mean()
    bounds = [baseline]
    ax.axhline(baseline, **line_style("dense"))
    for key in methods:
        subset = data.loc[data.method == key]
        if subset.empty:
            continue
        per_seed = subset.groupby(["rank", "seed"])["test_error_pct"].mean()
        grouped = per_seed.groupby(level="rank")
        mean, se = grouped.mean(), grouped.sem().fillna(0)
        x, y, err = mean.index.to_numpy(), mean.to_numpy(), se.to_numpy()
        style = line_style(key)
        bounds.extend((min(y - err), max(y + err)))
        ax.fill_between(x, y - err, y + err, color=style["color"],
                        alpha=0.13 if key in ("rotate", "svd") else 0.08,
                        linewidth=0, zorder=1)
        ax.plot(x, y, **style)
    ranks = np.sort(data["rank"].unique())
    ax.set_xscale("log", base=2)
    pad = max(0.15, 0.056 * np.log2(ranks[-1] / ranks[0]))
    ax.set_xlim(ranks[0] / 2**pad, ranks[-1] * 2**pad)
    if len(ranks) > 8 or (len(ranks) > 1 and
                         np.diff(np.log2(ranks)).min() < 0.105 * np.ptp(np.log2(ranks))):
        ranks = 2.0 ** np.arange(np.ceil(np.log2(ranks[0])),
                                 1 + np.floor(np.log2(ranks[-1])))
        if len(ranks) > 10:
            ranks = ranks[::2]
    ax.tick_params(axis="x",labelsize=11)
    ax.xaxis.set_major_locator(FixedLocator(ranks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    return min(bounds), max(bounds)


def plot_error(data, joint=False):
    if data.empty:
        return
    methods = [m for m in STYLES if m != "dense" and m in data.method.unique()]
    handles = [Line2D([], [], **line_style(m)) for m in methods + ["dense"]]
    if joint:
        handles[0].set_label("Joint rotation")
        handles[1].set_label("Joint SVD")
    title = ("Test error with both layers compressed" if joint
             else "Test error by retained rank")
    description = ("Equal ranks in FC1 and FC2" if joint else "One layer compressed at a time")
    seeds = seed_label(data, ["dataset", "layer", "method", "rank"])
    stat = f"Mean ± 1 SE across {seeds}" if data.seed.nunique() > 1 else seeds
    log_y = data["test_error_pct"].min() > 0 and data["dense_error_pct"].min() > 0
    datasets = [ds for ds in DATASETS if ds in data.dataset.unique()]
    nrows, ncols = (1, len(datasets)) if joint else (len(datasets), 2)
    fig, axes = figure(title, f"{description}   ·   {stat}", handles, nrows, ncols)
    for i, ds in enumerate(datasets):
        cells = []
        for j, layer in enumerate([None] if joint else LAYERS):
            ax = axes[0, i] if joint else axes[i, j]
            subset = data[data.dataset == ds]
            if layer:
                subset = subset[subset.layer == layer]
            if subset.empty:
                ax.set_visible(False)
                continue
            panel_title(ax, ds, layer)
            cells.append((ax, error_panel(ax, subset, methods)))
            if joint or i == nrows - 1:
                ax.set_xlabel("Rank per layer" if joint else "Retained rank")
            if (i if joint else j) == 0:
                ax.set_ylabel("Test error (%)")
        if cells:
            limits = min(v[0] for _, v in cells), max(v[1] for _, v in cells)
            for ax, _ in cells:
                configure_error_axis(ax, limits, log_y and limits[0] > 0)
    save(fig, "ecs_joint.png" if joint else "ecs_rank.png")


def matched_joint(data):
    keys = ["dataset", "seed", "rank"]
    dual = data[data.method.isin(["joint", "joint_svd"])].copy()
    if dual.empty:
        return dual
    dual = dual[dual.groupby(keys)["method"].transform("nunique") == 2].copy()
    dual["layer"] = "BOTH"
    dual["method"] = dual.method.replace({"joint": "rotate", "joint_svd": "svd"})
    return dual


def plot_occupations(data):
    global CONTROL
    if CONTROL is None and (ROOT/"control_occupations.csv").exists():
        CONTROL=load("control_occupations.csv")
    data = data[(data.method == "rotate") & (data["rank"] == RANK)].copy()
    if data.empty:
        raise ValueError(f"No rotated occupation records for rank {RANK}.")
    valid = np.isfinite(data.lambda_raw) & (data.lambda_raw > 0) & np.isfinite(data.p_mean)
    if not valid.all():
        warnings.warn(f"Skipping {(~valid).sum()} nonpositive or nonfinite points on log x.")
        data = data.loc[valid].copy()
    seeds = seed_label(data, ["dataset", "layer", "mode"])
    handles = [
        Line2D([], [], color=BLUE, linestyle="none", marker="o", markersize=7,
               markeredgewidth=0, alpha=0.36, label="Individual seeds"),
        Line2D([], [], color=BLUE, linewidth=2.25, label="Two starts"),
        Line2D([], [], color=ORANGE, linewidth=1.85, label="SVD step"),
        Line2D([], [], color="#138575",linewidth=1.7,linestyle="--",label="Slope-MP cut"),
    ]
    if CONTROL is not None:
        handles.insert(2,Line2D([],[],color="#A04487",linestyle="--",lw=1.85,label="SVD start only"))
    fig, axes = figure(f"Singular mode occupation at rank {RANK}",
                       f"Right singular vectors   ·   {seeds}   ·   Mean curve uses geometric mean λ",
                       handles, legend_cols=5)
    for i, ds in enumerate(DATASETS):
        for j, layer in enumerate(LAYERS):
            ax = axes[i, j]
            frame = data[(data.dataset == ds) & (data.layer == layer)]
            if frame.empty:
                ax.set_visible(False)
                continue
            panel_title(ax, ds, layer)
            points = frame.groupby(["seed", "mode"], as_index=False)[["lambda_raw", "p_mean"]].mean()
            points["log_lambda"] = np.log(points.lambda_raw)
            means = points.groupby("mode")[["log_lambda", "p_mean"]].mean().sort_index()
            lambdas = np.exp(means.log_lambda)
            left, right = np.log10(points.lambda_raw.min()), np.log10(points.lambda_raw.max())
            padding = max(0.045, (right - left) * 0.038)
            x0, x1 = 10**(left - padding), 10**(right + padding)
            ax.set_xscale("log")
            ax.set_xlim(x0, x1)
            ax.set_ylim(-0.048, 1.048)
            ax.set_yticks(np.linspace(0, 1, 6))
            # Place the hard threshold midway between the two adjacent modes in log λ.
            if RANK==len(lambdas):
                ax.axhline(1.0, color=ORANGE, linewidth=1.75, zorder=2)
            if RANK in lambdas.index and RANK + 1 in lambdas.index:
                cutoff = np.sqrt(lambdas.loc[RANK] * lambdas.loc[RANK + 1])
                ax.plot([x0, cutoff, cutoff, x1], [0, 0, 1, 1], color=ORANGE,
                        linewidth=1.75, alpha=0.95, zorder=2)
            ks=frame.groupby("seed").slope_mp_k.first()
            cuts=[]
            for seed,k in ks.items():
                seq=points[points.seed==seed].set_index("mode").lambda_raw
                if k in seq.index and k+1 in seq.index:
                    cuts.append(np.sqrt(seq.loc[k]*seq.loc[k+1]))
            if cuts:
                ax.axvline(np.exp(np.mean(np.log(cuts))),linestyle="--",lw=1.65,color="#138575",zorder=2)
            ax.scatter(points.lambda_raw, points.p_mean, s=19, alpha=0.245,
                       linewidths=0, color=BLUE, zorder=3)
            ax.plot(lambdas, means.p_mean, color=BLUE, linewidth=1.85,
                    solid_joinstyle="round", zorder=4)
            if CONTROL is not None:
                solo=CONTROL[(CONTROL.method=="rotate")&(CONTROL["rank"]==RANK)&
                             (CONTROL.dataset==ds)&(CONTROL.layer==layer)]
                q=solo.groupby("mode").p_mean.mean().reindex(means.index)
                assert q.notna().all()
                ax.plot(lambdas, q, color="#A04487",linewidth=1.6,linestyle=(0,(4,3)),zorder=5)
            powers = np.arange(np.ceil(left - padding), 1 + np.floor(right + padding))
            if len(powers) >= 2:
                ax.xaxis.set_major_locator(FixedLocator(10**powers[::int(np.ceil(len(powers) / 6))]))
            else:
                ax.xaxis.set_major_locator(FixedLocator(np.geomspace(10**left, 10**right, 4)))
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2g}"))
            ax.xaxis.set_minor_locator(NullLocator())
            if i == len(DATASETS) - 1:
                ax.set_xlabel("Eigenvalue  λ = σ²")
            if j == 0:
                ax.set_ylabel("Occupation")
    save(fig, "ecs_occupations.png")


if __name__ == "__main__":
    results = load("ranks.csv")
    single = results[results.method.isin(set(STYLES) - {"dense"}) &
                     results.layer.isin(LAYERS)].copy()
    plot_error(single[single["rank"].isin([1,2,4,8,12,16,24,32,48,64,96,128,192,256])])
    plot_error(matched_joint(results), joint=True)
    plot_occupations(load("occupations.csv"))
