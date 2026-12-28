"""Phone-sized Open-Sci 400M plots. Only valid α values enter the means.

Pass the full archive, including the first numbered checkpoint and, when
available, main. Each series chooses its own first step to omit. Missing
observations stay missing. A data set gets its own directory.
"""
from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd


INK, SLATE, GRID, PAPER = "#102b3a", "#485e6a", "#d9e3e7", "#fcfdfb"
ROLES = ("K", "Q", "native")
ESTIMATORS = ("MLE", "Slope-MP")
COLORS = {"K": "#1664ab", "Q": "#bd4b16", "native": "#047660", "ppl": INK}
TITLES = {"K": "Keys", "Q": "Queries", "native": "All weights", "ppl": "Test PPL"}
MARKERS = {"K": "o", "Q": "D", "native": "s"}
STYLE = {
    "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.spines.bottom": False, "axes.axisbelow": True,
    "axes.formatter.useoffset": False, "axes.labelsize": 12, "xtick.labelsize": 11,
    "ytick.labelsize": 11, "path.simplify": False, "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round", "text.usetex": False,
}


def _numbered(frame, label):
    if "dataset" in frame:
        frame = frame[frame["dataset"].eq(label)]
    frame = frame.copy()
    frame["step"] = pd.to_numeric(frame["step"], errors="coerce")
    ok = frame["step"].notna()
    if "tag" in frame:
        ok &= ~frame.tag.isin(["main", "release", "final"])
    if "run_unit" in frame:
        ok &= ~frame.run_unit.isin(["release", "endpoint"])
    return frame[ok].copy()


def _step(n):
    n = int(n)
    return f"{n//1000}k" if n and n % 1000 == 0 else f"{n:,}"


def _value(x):
    return f"{x:.2f}" if np.isfinite(x) else "—"


def _limits(values, include_two=False, margin=.09):
    valid = np.asarray(values, dtype=float).ravel()
    valid = valid[np.isfinite(valid)]
    if not len(valid):
        return (1, 3) if include_two else (0, 1)
    lo, hi = valid.min(), valid.max()
    if include_two:
        lo, hi = min(lo, 2), max(hi, 2)
    pad = margin * max(hi - lo, .02 * max(abs(lo), abs(hi)), .05)
    return lo - pad, hi + pad


class _Series:
    def __init__(self, means, label):
        self.label = str(label)
        frame = _numbered(means, label)
        raw = np.sort(frame["step"].unique().astype(int))
        if len(raw) < 3:
            raise ValueError(f"{label} needs at least three numbered checkpoints")
        self.omitted, self.steps = raw[0], raw[1:]
        expected = frame.loc[frame.scope.isin(["K", "Q"]), "expected"].unique()
        if len(expected) != 1 or not int(expected[0]) > 0:
            raise ValueError(f"Inconsistent number of K/Q blocks for {label}")
        self.nblocks = int(expected[0])
        # Keep holes at missing, regularly spaced saves. No fitted interpolation.
        gap = np.gcd.reduce(np.diff(raw))
        if gap > 0 and (raw[-1] - raw[0]) // gap <= len(raw) * 2:
            self.steps = np.arange(raw[1], raw[-1] + 1, gap)
        self.lo, self.hi = self.steps[0], self.steps[-1]
        frame = frame[frame.step > self.omitted]
        if frame.groupby("step").ppl.nunique().gt(1).any():
            raise ValueError(f"Conflicting test PPL for {label}")
        self.ppl = frame.groupby("step").ppl.first().reindex(self.steps).to_numpy(dtype=float, na_value=np.nan)
        self.panels = {}
        for est in ESTIMATORS:
            for role in ROLES:
                group = frame[frame.estimator.eq(est) & frame.scope.eq(role)].set_index("step").reindex(self.steps)
                self.panels[est, role] = group

    def values(self, estimator, role, field="gram_weighted"):
        if role == "ppl":
            return self.ppl
        return self.panels[estimator, role][field].to_numpy(dtype=float, na_value=np.nan)


def _text(fig, x, y, s, size=12, color=INK, bold=False, ha="left", width=None, **kwargs):
    t = fig.text(x, y, s, fontsize=size, color=color, weight="bold" if bold else "normal",
                 ha=ha, va="center", **kwargs)
    if width:
        px = t.get_window_extent(fig.canvas.get_renderer()).width
        maximum = fig.bbox.width * width
        if px > maximum:
            t.set_fontsize(maximum * size / px * .995)
    return t


def _rule(fig, y):
    fig.add_artist(Line2D([.05, .95], [y, y], transform=fig.transFigure, color="#ccdadd", lw=.8))


def _canvas(label, title, subtitle):
    fig = Figure(figsize=(9, 12), dpi=180, facecolor=PAPER)
    FigureCanvasAgg(fig)
    _text(fig, .05, .963, "WEIGHTWATCHER   /   0.9.5", 10.5, SLATE, True)
    _text(fig, .95, .963, f"OPEN-SCI   /   400M   /   {label}", 10.5, SLATE, True, "right", width=.54)
    _rule(fig, .941)
    _text(fig, .047, .903, title, 25, INK, True, width=.90)
    _text(fig, .05, .861, subtitle, 12.2, SLATE, width=.90)
    return fig


def _foot(fig, top, bottom):
    _rule(fig, .079)
    _text(fig, .05, .054, top, 10.6, SLATE, width=.90)
    _text(fig, .05, .030, bottom, 10.6, SLATE, width=.90)


def _save(fig, dest, name):
    path = Path(dest) / f"{name}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=PAPER, pil_kwargs={"quality": 94, "subsampling": 0})
    fig.clear()
    return path


def _panel(fig, box, bins=4):
    ax = fig.add_axes(box, facecolor="none")
    ax.grid(axis="y", color=GRID, lw=.85)
    ax.tick_params(axis="both", colors=SLATE, length=0, pad=5)
    ax.yaxis.set_major_locator(MaxNLocator(bins, steps=[1, 2, 2.5, 5, 10]))
    return ax


def _time(ax, lo, hi, n=4, label=False, hidden=False):
    pad = (hi - lo) * .024
    ax.set_xlim(lo - pad, hi + pad)
    if lo == 4000 and hi == 72000:
        ticks = [4000, 24000, 48000, 72000] if n == 4 else [4000, 12000, 24000, 36000, 48000, 60000, 72000]
    else:
        mid = MaxNLocator(n-1, steps=[1, 2, 2.5, 5, 10], integer=True).tick_values(lo, hi)
        ticks = [lo, *[t for t in mid if lo + .68*(hi-lo)/(n-1) <= t <= hi - .68*(hi-lo)/(n-1)], hi]
    ax.set_xticks(ticks, [_step(v) for v in ticks])
    if hidden:
        ax.tick_params(labelbottom=False)
    if label:
        ax.set_xlabel("Training step", color=SLATE, labelpad=7)


def _trace(ax, x, y, role, ms=4.6, lw=1.95):
    ax.plot(x, y, lw=lw, color=COLORS[role], marker=MARKERS.get(role, "o"), ms=ms,
            mec=PAPER, mew=.6, zorder=4)
    if not np.isfinite(y).any():
        ax.text(.5, .5, "No valid fits", transform=ax.transAxes, ha="center", color=SLATE)


def _two(ax):
    if ax.get_ylim()[0] <= 2 <= ax.get_ylim()[1]:
        ax.axhline(2, color="#586977", linestyle=(0, (4, 4)), lw=1.2, zorder=2)


def _overview(d, dest):
    fig = _canvas(d.label, "Open-Sci 400M through training",
                  f"{int(np.isfinite(d.ppl).sum())} scored steps from {d.lo:,} to {d.hi:,}   ·   WikiText-2 test   ·   64 × 256 targets")
    _text(fig, .05, .806, "Test perplexity", 16, INK, True)
    _text(fig, .95, .806, f"{_value(d.ppl[0])}  →  {_value(d.ppl[-1])}", 14, INK, True, "right")
    ax = _panel(fig, [.116, .636, .826, .140])
    _time(ax, d.lo, d.hi, 7, hidden=True)
    _trace(ax, d.steps, d.ppl, "ppl", 5.25, 2.05)
    ax.set_ylim(*_limits(d.ppl, margin=.11))
    for est, y in zip(ESTIMATORS, [.567, .325]):
        _text(fig, .05, y, est + "  α", 16, INK, True)
        ax = _panel(fig, [.116, y-.185, .826, .153], 5)
        _time(ax, d.lo, d.hi, 7, label=est == "Slope-MP", hidden=est == "MLE")
        for role, xx, width in zip(ROLES, [.344, .524, .756], [.15, .195, .18]):
            vals = d.values(est, role)
            fig.add_artist(Line2D([xx], [y], marker=MARKERS[role], color=COLORS[role], ms=7,
                                  lw=0, transform=fig.transFigure))
            _text(fig, xx+.018, y, TITLES[role] + "  " + _value(vals[-1]), 11.0, COLORS[role], True, width=width)
            _trace(ax, d.steps, vals, role)
        ax.set_ylim(*_limits([d.values(est, role) for role in ROLES], True))
        _two(ax)
    _foot(fig, f"Means use Gram effective rank. Legend values refer to step {d.hi:,}. The dashed line marks α = 2.",
          f"Only valid fits enter each mean. The plot omits step {d.omitted:,} and the separate final release.")
    return _save(fig, dest, "training")


def _scatter(d, dest):
    fig = _canvas(d.label, "Mean α and test perplexity", "Each point represents one checkpoint. Color runs from early to late training.")
    cm = LinearSegmentedColormap.from_list("timeline", ["#d39129", "#bc583b", "#744b8b", "#163c7c"])
    norm = Normalize(d.lo, d.hi)
    for i, est in enumerate(ESTIMATORS):
        _text(fig, [.297, .756][i], .804, est, 16, INK, True, "center")
        for role, y in zip(ROLES, [.606, .397, .188]):
            left = .123 + .459 * i
            ax = _panel(fig, [left, y, .362, .128], 3)
            x = d.values(est, role)
            valid = np.isfinite(x) & np.isfinite(d.ppl)
            rho = "—"
            if valid.sum() > 1 and np.ptp(x[valid]) and np.ptp(d.ppl[valid]):
                r = pd.Series(x[valid]).rank().corr(pd.Series(d.ppl[valid]).rank())
                rho = f"{r:+.2f}"
            _text(fig, left, y+.151, TITLES[role], 12.2, COLORS[role], True)
            _text(fig, left+.362, y+.151, "ρ = " + rho, 11.6, SLATE, True, "right")
            ax.scatter(x[valid], d.ppl[valid], c=d.steps[valid], s=45, cmap=cm, norm=norm,
                       edgecolors=PAPER, lw=.55, zorder=4)
            ax.set_ylim(*_limits(d.ppl))
            ax.set_xlim(*_limits(x[valid], margin=.1))
            ax.xaxis.set_major_locator(MaxNLocator(3, min_n_ticks=2))
            ax.tick_params(axis="both", labelsize=10.4, pad=4)
            ax.grid(axis="x", lw=.6, color=GRID)
            if role == "native":
                ax.set_xlabel("Weighted mean α", labelpad=5, color=SLATE, fontsize=11.3)
    _text(fig, .024, .459, "WikiText-2 test perplexity", 12, SLATE, False, "center", rotation=90)
    _text(fig, .05, .108, f"Step {d.lo:,}", 10.8, SLATE, True)
    ax = fig.add_axes([.222, .102, .554, .012])
    ax.imshow(np.linspace(0, 1, 300)[None, :], aspect="auto", cmap=cm)
    ax.set_axis_off()
    _text(fig, .947, .108, f"Step {d.hi:,}", 10.8, SLATE, True, "right")
    _foot(fig, "ρ is Spearman rank correlation over observed pairs. Horizontal scales vary by panel.",
          f"Means use Gram effective rank. The plots omit step {d.omitted:,} and the separate final release.")
    return _save(fig, dest, "perplexity")


def _spread(d, dest):
    fig = _canvas(d.label, "How much do blocks differ?", f"Shading spans the middle 50% of available α estimates across the {d.nblocks} transformer blocks.")
    for i, est in enumerate(ESTIMATORS):
        _text(fig, [.3, .753][i], .803, est, 16, INK, True, "center")
        for role, y in zip(("K", "Q"), (.535, .208)):
            left = .113 + .457*i
            ax = _panel(fig, [left, y, .37, .196])
            vals = d.values(est, role)
            _text(fig, left, y+.225, TITLES[role], 13.2, COLORS[role], True)
            _text(fig, left+.37, y+.225, f"α at {_step(d.hi)}   {_value(vals[-1])}", 11, SLATE, True, "right")
            q1, q3 = (d.values(est, role, f) for f in ("layer_q25", "layer_q75"))
            ax.fill_between(d.steps, q1, q3, alpha=.17, color=COLORS[role], lw=0)
            _trace(ax, d.steps, vals, role, 3.6, 1.8)
            bounds = [d.values(e, role, k) for e in ESTIMATORS for k in ("layer_q25","layer_q75","gram_weighted")]
            ax.set_ylim(*_limits(bounds, True))
            _time(ax, d.lo, d.hi, label=role == "Q")
            ax.tick_params(labelsize=10.7)
            _two(ax)
            if not i:
                ax.set_ylabel("α", rotation=0, labelpad=10, va="center", color=INK, fontsize=14)
            counts = d.values(est, role, "weighted_valid")
            counts = counts[np.isfinite(d.ppl)].astype(int)
            count = str(counts.min()) if counts.min() == counts.max() else f"{counts.min()}–{counts.max()}"
            _text(fig, left+.185, y - (.081 if role == "Q" else .052), f"{count} of {d.nblocks} blocks per step",
                  10.8, SLATE, False, "center")
    _foot(fig, "Lines show Gram effective-rank-weighted means. Bands show the 25th–75th percentiles by block.",
          f"The dashed line marks α = 2. Gaps mark unavailable observations from {d.lo:,} to {d.hi:,}.")
    return _save(fig, dest, "blocks")


def _layers(d, matrices, dest):
    fig = _canvas(d.label, "Keys and queries by block", "Each cell shows one fitted α. Gray marks an unavailable estimate.")
    raw = _numbered(matrices, d.label)
    raw = raw[raw.step.isin(d.steps) & raw.ww_role.isin(["K", "Q"])].copy()
    ok = raw.status.eq("success") if "status" in raw else raw.fit_ok.eq(True)
    raw["v"] = raw.alpha.where(ok & np.isfinite(raw.alpha) & raw.alpha.gt(1))
    upper = max(2.5, np.ceil(raw.v.max()*2)/2)
    norm = TwoSlopeNorm(vmin=1, vcenter=2, vmax=upper)
    cm = LinearSegmentedColormap.from_list("two", ["#9d4221", "#efab6d", "#fff8d6", "#8fadce", "#0d467d"])
    cm.set_bad("#747880")
    for i, est in enumerate(ESTIMATORS):
        _text(fig, [.291, .752][i], .803, est, 16, INK, True, "center")
        for role, y in zip(("K", "Q"), (.511, .222)):
            g = raw[raw.ww_estimator.eq(est) & raw.ww_role.eq(role)]
            cells = g.pivot(index="ww_block", columns="step", values="v").reindex(index=range(d.nblocks), columns=d.steps)
            left = .105 + .462*i
            ax = fig.add_axes([left, y, .386, .218])
            _text(fig, left, y+.242, TITLES[role], 13, COLORS[role], True)
            _text(fig, left+.386, y+.242, f"{cells.count().sum():,} / {cells.size:,} fits", 10.7, SLATE, False, "right")
            im = ax.imshow(cells.to_numpy(dtype=float, na_value=np.nan), norm=norm, cmap=cm,
                           aspect="auto", interpolation="nearest")
            if d.lo == 4000 and d.hi == 72000 and len(d.steps) == 35:
                ticks = np.array([0, 10, 22, 34])
            else:
                ticks = np.unique(np.linspace(0, len(d.steps)-1, 4).round().astype(int))
            ax.set_xticks(ticks, [_step(v) for v in d.steps[ticks]])
            ax.set_yticks(np.unique(np.linspace(0, d.nblocks-1, 5).round().astype(int)))
            ax.tick_params(axis="both", colors=SLATE, length=0, pad=4, labelsize=10.5)
            if not i:
                ax.set_ylabel("Block", color=SLATE, fontsize=11, labelpad=3)
            if role == "Q":
                ax.set_xlabel("Training step", color=SLATE, fontsize=11, labelpad=4)
    cb = fig.colorbar(im, cax=fig.add_axes([.15, .121, .725, .016]), orientation="horizontal")
    cb.outline.set_visible(False)
    cb.set_ticks([1, 1.5, 2, 2+(upper-2)*.5, upper])
    cb.ax.tick_params(length=0, colors=SLATE, labelsize=10)
    _text(fig, .11, .129, "α", 12, SLATE, True)
    _foot(fig, f"The color scale changes at α = 2. Each panel covers {d.nblocks} blocks and {int(np.isfinite(d.ppl).sum())} numbered saves.",
          f"The plots omit step {d.omitted:,} and the separate final release.")
    return _save(fig, dest, "layers")



def _release(d, means, matrices, dest):
    raw = matrices[matrices.tag.eq("main") & matrices.ww_role.isin(["K", "Q"])].copy()
    av = means[means.tag.eq("main") & means.scope.isin(["K", "Q"])]
    if "dataset" in raw:
        raw = raw[raw.dataset.eq(d.label)]
    if "dataset" in av:
        av = av[av.dataset.eq(d.label)]
    if len(av) != 4 or len(raw) != 4 * d.nblocks:
        raise ValueError(f"Incomplete release inventory for {d.label}")
    release = av.set_index(["estimator", "scope"])
    step = ""
    if "publisher_step" in av and av.publisher_step.notna().all():
        step = f"   ·   Step {int(av.publisher_step.iloc[0]):,}"
    fig = _canvas(d.label, "Keys and queries at release",
                  f"{d.nblocks} transformer blocks{step}   ·   WikiText-2 test perplexity {_value(av.ppl.iloc[0])}")
    raw["valid_alpha"] = raw.alpha.where(raw.status.eq("success") & np.isfinite(raw.alpha) & raw.alpha.gt(1))
    blocks = np.arange(d.nblocks)
    for i, est in enumerate(("Slope-MP", "MLE")):
        top = .803 - i * .353
        values = raw[raw.ww_estimator.eq(est)].pivot(index="ww_block", columns="ww_role", values="valid_alpha")
        values = values.reindex(index=blocks, columns=["K", "Q"])
        _text(fig, .05, top, est, 15, INK, True)
        ax = _panel(fig, [.114, top-.247, .828, .207], bins=5)
        ax.set_xlim(-.45, blocks[-1]+.45)
        ax.set_ylim(*_limits(values.to_numpy(), include_two=True, margin=.1))
        ax.set_xticks(np.unique(np.linspace(0, blocks[-1], min(d.nblocks, 9)).round().astype(int)))
        ax.set_ylabel("α", rotation=0, labelpad=12, va="center", color=INK, fontsize=15)
        if i:
            ax.set_xlabel("Transformer block", labelpad=7, color=SLATE)
        _two(ax)
        for role, xx in (("K", .295), ("Q", .625)):
            row = release.loc[(est,role)]
            a = values[role].to_numpy(dtype=float, na_value=np.nan)
            fig.add_artist(Line2D([xx], [top], marker=MARKERS[role], color=COLORS[role], ms=7,
                                  lw=0, transform=fig.transFigure))
            _text(fig, xx+.019, top, f"{TITLES[role]}  {_value(row.gram_weighted)}   ·   {int(row.weighted_valid)}/{d.nblocks} fits",
                  11.5, COLORS[role], True, width=.299)
            if np.isfinite(a).any():
                _trace(ax, blocks, a, role, 6.4, 1.9)
        if not np.isfinite(values.to_numpy()).any():
            ax.text(.5, .6, "No valid fits", transform=ax.transAxes, ha="center", color=SLATE)
    _foot(fig, "Markers show individual fits. Gaps indicate missing estimates. The dashed line marks α = 2.",
          "Legends show Gram effective-rank-weighted means over successful fits. Each panel has its own scale.")
    return _save(fig, dest, "release")


def per_dataset(means, matrices, label, dest):
    """Create trajectory plots and direct block profiles of the final release."""
    d = _Series(means, label)
    with mpl.rc_context(STYLE):
        return [_overview(d, dest), _scatter(d, dest), _spread(d, dest), _layers(d, matrices, dest),
                _release(d, means, matrices, dest)]


ORDER = ("C4", "Pile", "SlimPajama", "FineWeb-Edu", "DCLM", "Nemotron-CC-HQ", "HPLT 2.0", "CommonCorpus")


def _series_label(ds):
    return f"{len(ds)} TRAINING SET" + ("S" if len(ds) > 1 else "")


def _comparison_ppl(ds, dest):
    fig = _canvas(_series_label(ds), "Test perplexity through training",
                  "WikiText-2 test   ·   64 × 256 targets   ·   First and last displayed scores above each curve")
    lo, hi = min(d.lo for d in ds), max(d.hi for d in ds)
    limits = _limits(np.concatenate([d.ppl for d in ds]))
    cols = min(len(ds), 2)
    rows = (len(ds) + cols - 1) // cols
    width = .38 if cols == 2 else .83
    for i, d in enumerate(ds):
        row, col = divmod(i, cols)
        left, y = .105 + col*.461, .818 - (row+1)*(.672/rows)
        height = .672/rows - .063
        ax = _panel(fig, [left, y, width, height], 3 if rows >= 3 else 5)
        _text(fig, left, y+height+.023, d.label, 12.5, INK, True, width=width*.54)
        span = f"{_value(d.ppl[0])} → {_value(d.ppl[-1])}"
        _text(fig, left+width, y+height+.023, span, 10.8, SLATE, True, "right", width=width*.44)
        _time(ax, lo, hi, n=4 if cols == 2 else 7, hidden=i+cols < len(ds))
        _trace(ax, d.steps, d.ppl, "ppl", 3.65 if cols == 2 else 5.5, 1.8 if cols == 2 else 2.5)
        ax.set_ylim(*limits)
        ax.tick_params(labelsize=10)
    _text(fig, .516, .097, "Training step", 11, SLATE, False, "center")
    note = "All panels share the same scales. Lower test perplexity is better."
    if any(d.lo != lo or d.hi != hi for d in ds):
        note = "Shared axes show differences in the steps available for each training set. Lower test perplexity is better."
    _foot(fig, note, "Each curve omits the first numbered checkpoint and the separate final release.")
    return _save(fig, dest, "comparison")


def _spark_comparison(ds, est, dest):
    fig = _canvas(_series_label(ds), f"{est} α and perplexity through training",
                  "Each column shares a vertical scale. Values under the curves are the last numbered scores.")
    lo, hi = min(d.lo for d in ds), max(d.hi for d in ds)
    roles = ("ppl", *ROLES)
    width = .163
    pitch = .638 / len(ds)
    _text(fig, .05, .803, "Training set", 11.7, INK, True, width=.158)
    _text(fig, .05, .780, "Steps shown", 10.3, SLATE)
    for i, d in enumerate(ds):
        bottom = .758 - (i+1)*pitch
        _text(fig, .05, bottom + pitch*.61, d.label, 11.6, INK, True, width=.161)
        _text(fig, .05, bottom + pitch*.61-.021, f"{_step(d.lo)} – {_step(d.hi)}", 10.4, SLATE)
        _rule(fig, bottom)
    _rule(fig, .758)
    for col, role in enumerate(roles):
        left = .226 + col*.187
        center = left + width/2
        vals = np.concatenate([d.values(est, role) for d in ds])
        limits = _limits(vals, margin=.055)
        text = TITLES[role] + (" α" if role != "ppl" else "")
        _text(fig, center, .803, text, 11.7, COLORS[role], True, "center", width=width)
        _text(fig, center, .780, f"{limits[0]:.2f} – {limits[1]:.2f}", 10, SLATE, False, "center", width=width)
        for i, d in enumerate(ds):
            bottom = .758 - (i+1)*pitch
            ax = fig.add_axes([left, bottom+.029, width, pitch-.04], facecolor="none")
            ax.set_axis_off()
            ax.set_xlim(lo - .023*(hi-lo), hi + .023*(hi-lo))
            ax.set_ylim(*limits)
            y = d.values(est, role)
            if role != "ppl":
                _two(ax)
            ax.plot(d.steps, y, color=COLORS[role], lw=1.55, marker="o", ms=2.15, mew=0)
            if np.isfinite(y[-1]):
                ax.plot(d.hi, y[-1], "o", color=COLORS[role], ms=4.2, clip_on=False)
            _text(fig, center, bottom+.014, _value(y[-1]), 10.5, COLORS[role], True, "center")
    _text(fig, .5, .098, f"Training steps from {lo:,} to {hi:,} across every panel", 10.8, SLATE, False, "center")
    _foot(fig, "Means use Gram effective rank. Dashed lines mark α = 2 where it falls within the displayed range.",
          "The first numbered checkpoint and the separate final release are excluded for each training set.")
    return _save(fig, dest, "comparison_" + est.replace("-", "_"))


def comparison(means, dest):
    """Plot aligned numbered checkpoints for up to eight datasets, preserving gaps."""
    labels = list(means.dataset.dropna().unique())
    labels.sort(key=lambda label: ORDER.index(label) if label in ORDER else len(ORDER))
    if not 1 <= len(labels) <= 8:
        raise ValueError("The comparison expects one to eight training sets.")
    ds = [_Series(means, label) for label in labels]
    with mpl.rc_context(STYLE):
        return [_comparison_ppl(ds, dest), *[_spark_comparison(ds, est, dest) for est in ESTIMATORS]]
