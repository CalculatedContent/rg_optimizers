"""Recovery of the planted density exponent in correlated spectra."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

METHODS = ("WWFit", "KS10", "CutoffMLE", "SlopeMP")
COLORS = ("#45556a", "#bd641c", "#8164a7", "#00786d")
MARKS = ("o", "^", "s", "D")
LABELS = ("WWFit", "KS10", "Cutoff MLE", "Slope MP")
PANELS = (("ar1", "near", "A   Correlated Gaussian residual"),
          ("shakespeare", "graft", "B   Trained Shakespeare residual"))
REPS = 5000


def intervals(d):
    """Ratio-of-sums percentile bootstrap. Resample seeds jointly across methods."""
    out = []
    rng = np.random.default_rng(142026)
    for regime, arm, _ in PANELS:
        panel = d[(d.regime == regime) & (d.arm == arm)]
        seeds = np.sort(panel.seed.unique())
        if not len(seeds):
            continue
        if regime == "ar1":
            cells = [g.seed.unique() for _, g in panel.groupby(["m", "Q", "fraction"])]
        else:
            cells = [seeds]
        seeds = np.concatenate(cells)
        if len(np.unique(seeds)) != len(seeds):
            raise ValueError("A simulation seed belongs to multiple strata")
        weights = np.hstack([rng.multinomial(len(c), np.full(len(c), 1/len(c)), REPS)
                             for c in cells])
        for (method, alpha), g in panel.groupby(["method", "alpha"]):
            by_seed = (g.groupby("seed").estimate.agg(["sum", "count"])
                       .reindex(seeds, fill_value=0))
            den = weights @ by_seed["count"].to_numpy()
            num = weights @ by_seed["sum"].to_numpy()
            valid = den > 0
            lo = hi = np.nan
            ns = int((by_seed["count"] > 0).sum())
            if ns > 1:
                lo, hi = np.quantile(num[valid]/den[valid], [.025, .975])
            out.append(dict(regime=regime, arm=arm, method=method, alpha=alpha,
                            estimate=g.estimate.mean(), lo=lo, hi=hi,
                            seeds_observed=ns, seeds_total=len(seeds),
                            n=g.estimate.count(), attempts=len(g), boot_valid=valid.sum()))
    return pd.DataFrame(out, columns=["regime", "arm", "method", "alpha", "estimate",
                                     "lo", "hi", "seeds_observed", "seeds_total",
                                     "n", "attempts", "boot_valid"])


def summarize(d, cols):
    return (d.groupby(cols, dropna=False)
            .agg(attempts=("estimate", "size"), n=("estimate", "count"),
                 mean_estimate=("estimate", "mean"), median_estimate=("estimate", "median"),
                 bias=("error", "mean"), mae=("abs_error", "mean"),
                 coverage=("valid", "mean")).reset_index())


def matched(d):
    """Require the same spectrum to succeed in all three primary estimators."""
    methods = ("WWFit", "KS10", "SlopeMP")
    fields = ["regime", "arm", "m", "Q", "fraction", "side", "seed", "layer", "alpha",
              "rep", "spectrum_sha256", "spec_id", "spectrum_id"]
    keys = [k for k in fields if k in d.columns]
    x = d[d.method.isin(methods)].copy()
    if x.duplicated(keys + ["method"]).any():
        raise ValueError("Duplicate recovery key. Include a unique spectrum identifier.")
    complete = x.groupby(keys, dropna=False).valid.transform("sum").eq(len(methods))
    x.loc[~complete, ["estimate", "error", "abs_error"]] = np.nan
    x["valid"] = complete
    return summarize(x, ["regime", "arm", "alpha", "method"])


def figure(d, points, out):
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9,
                         "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#9faab5"}):
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 5.2), sharey=True)
        fig.subplots_adjust(left=.084, right=.976, top=.88, bottom=.39, wspace=.14)
        values = points[["estimate", "lo", "hi"]].to_numpy(float).ravel()
        low, high = np.nanmin(np.r_[1.7, values]), np.nanmax(np.r_[4.1, values])
        pad = .055*(high - low)
        for axis, (regime, arm, title) in zip(axes, PANELS):
            tab = d[(d.regime == regime) & (d.arm == arm)]
            axis.set_title(title, loc="left", fontweight="bold", color="#162b42", pad=10, size=10)
            axis.plot([1.65, 4.16], [1.65, 4.16], ls="--", lw=1.2, color="#607387")
            axis.set(xlim=(1.65, 4.16), ylim=(low-pad, high+pad), xlabel=r"Planted $\alpha$")
            axis.set_xticks([1.8, 2, 2.2, 3, 4], ["1.8", "2", "2.2", "3", "4"])
            axis.set_axisbelow(True)
            axis.grid(axis="y", color="#e3e8ee", linewidth=.7)
            axis.tick_params(length=3, color="#9faab5")
            axis.set_xlabel(r"Planted $\alpha$", labelpad=5)
            def write(x, y, s, align="right", bold=False):
                axis.text(x, y, s, transform=axis.transAxes, ha=align, va="center",
                          fontsize=8.5, fontweight="bold" if bold else "normal", color="#162b42")
            write(.07, -.30, "Estimator", "left", True)
            write(.52, -.30, "MAE", bold=True)
            write(.98, -.30, "Valid / attempted", bold=True)
            axis.add_line(Line2D([0, 1], [-.343]*2, transform=axis.transAxes,
                                 clip_on=False, lw=.8, color="#b7c1cd"))
            for j, (name, color, marker) in enumerate(zip(METHODS, COLORS, MARKS)):
                pts = points[(points.regime == regime) & (points.method == name)].sort_values("alpha")
                x = pts.alpha.to_numpy(float) + (j-1.5)*.036
                axis.vlines(x, pts.lo.to_numpy(float), pts.hi.to_numpy(float), color=color, lw=1.35)
                axis.scatter(x, pts.estimate.to_numpy(float), marker=marker, color=color,
                             edgecolor="white", linewidths=.45, s=22, zorder=4)
                fit = tab[tab.method == name]
                n = fit.estimate.count()
                y = -.40-j*.094
                axis.scatter(.026, y, color=color, marker=marker, s=21, clip_on=False,
                             transform=axis.transAxes)
                write(.07, y, LABELS[j], "left")
                write(.52, y, f"{fit.abs_error.mean():.3f}" if n else "—")
                write(.98, y, f"{n:,} / {len(fit):,}")
        axes[0].set_ylabel(r"Mean estimated $\alpha$")
        fig.savefig(out / "recovery.pdf")
        fig.savefig(out / "recovery.png", dpi=300)
        plt.close(fig)
    (out / "caption_recovery.txt").write_text(
        "Recovery of known Pareto density exponents on two correlated backgrounds. "
        "A uses AR(1) Gaussian residuals (lag-one correlation 0.85) with a tail starting at one quarter of the largest "
        "residual eigenvalue. B replaces the largest squared singular values of matched "
        "Shakespeare key and query matrices at step 20,000 with Pareto draws starting at "
        "the largest retained eigenvalue. Here the target describes only the inserted component. "
        "The unmodified weights have no known exponent. The dashed line shows perfect mean "
        "recovery. Points give means over successful fits with slight horizontal offsets for "
        "legibility. Bars show 95% percentile intervals from 5,000 seed resamples, omitted "
        "with fewer than two contributing seeds. Panel A resamples within size, shape and tail fraction. Shakespeare has just five training seeds, "
        "so these intervals are descriptive. MAE averages absolute errors across individual "
        "successful fits, pooling planted exponents and tail fractions. Counts give each "
        "method's coverage. A separate table compares methods on common successful fits.\n")


def report(df, out):
    out.mkdir(parents=True, exist_ok=True)
    d = df.copy()
    d["valid"] = d.status.eq("ok") & np.isfinite(d.estimate)
    d.loc[~d.valid, "estimate"] = np.nan
    d["error"] = d.estimate - d.alpha
    d["abs_error"] = d.error.abs()
    known = d[d.alpha.notna()]
    by = ["regime", "arm", "alpha", "method"]
    summarize(known, by).to_csv(out/"recovery_by_alpha.csv", index=False)
    summarize(known, by+["m", "Q", "fraction", "side"]).to_csv(out/"recovery_cells.csv", index=False)
    matched(known).to_csv(out/"recovery_common.csv", index=False)
    controls = d[d.regime.isin(["gaussian", "lognormal"])].copy()
    controls["ten"] = controls.valid & controls.k.ge(10)
    counts = controls.groupby(["regime", "method", "m", "Q"]).agg(
        attempts=("valid", "size"), n=("valid", "sum"), valid_k_ge10=("ten", "sum"),
        valid_k_ge10_per_attempt=("ten", "mean"), median_estimate=("estimate", "median"))
    counts["k_ge10_among_valid"] = counts.valid_k_ge10/counts.n.replace(0, np.nan)
    counts.to_csv(out/"null_tail_counts.csv")
    raw = d[d.regime == "original"].copy()
    raw["optimizer"] = raw.side.map({"A": "SGDM", "B": "AdamW"})
    raw.groupby(["optimizer", "method"]).agg(
        attempts=("estimate", "size"), n=("estimate", "count"),
        median_estimate=("estimate", "median")).to_csv(out/"original_medians.csv")
    points = intervals(known)
    points.to_csv(out/"recovery_intervals.csv", index=False)
    figure(known, points, out)
