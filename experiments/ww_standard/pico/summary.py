"""Pico layer summaries. Only the returned Markdown belongs on GitHub."""

import numpy as np
import pandas as pd

ENDS = {"tiny": 126000, "small": 125000, "medium": 125000}
ROLES = {"K": 12, "Q": 12, "model": 86, "gate": 12, "V": 12, "down": 12,
         "O": 12, "up": 12, "embedding": 1, "head": 1}
ESTIMATORS = ["Slope-MP", "MLE"]
WINDOWS = {"last_quarter": .75, "last_sixth": 5/6, "post_init": 0}
METHODS = ["shifted_harmonic", "gram_arithmetic"]
KEY = ["size", "ww_estimator", "ww_role"]
META = ["size", "step", "revision", "paloma"]


def _prepare(df):
    d = df.reindex(columns=META + ["primary", "ww_estimator", "ww_role", "ww_block",
                                  "status", "alpha", "num_pl_spikes", "N",
                                  "gram_effective_rank"]).copy()
    for name in ["step", "paloma", "alpha", "num_pl_spikes", "N", "gram_effective_rank"]:
        d[name] = pd.to_numeric(d[name], errors="coerce").astype(float)
    d = d.loc[d.primary.eq(True) & d.step.gt(0) & np.isfinite(d.paloma) & d.paloma.gt(0)].copy()
    if not (d["size"].isin(ENDS).all() and d.ww_estimator.isin(ESTIMATORS).all()
            and d.ww_role.isin(set(ROLES) - {"model"}).all()):
        raise ValueError("Unrecognized Pico model, estimator or native role")
    if d[META].drop_duplicates().duplicated(["size", "step"]).any():
        raise ValueError("Ambiguous primary checkpoint or Paloma value")
    if d.duplicated(KEY + ["step", "ww_block"]).any():
        raise ValueError("Duplicate native matrix and estimator")
    d["step"] = d.step.astype(int)
    valid = d.status.eq("success") & np.isfinite(d.alpha) & d.alpha.gt(1)
    d["a"] = d.alpha.where(valid)
    k, n, rank = d.num_pl_spikes, d.N, d.gram_effective_rank
    d["tail"] = (k/n).where(valid & np.isfinite(k) & np.isfinite(n) & k.gt(0) & k.le(n))
    d["inverse"] = d["tail"] / (d.a - 1)
    d["rank_w"] = rank.where(valid & np.isfinite(rank) & rank.gt(0))
    d["rank_alpha"] = d.rank_w * d.a
    d["paired"] = d["tail"].notna() & d.rank_w.notna()
    return d


def _points(d, common):
    # Freeze block identities before duplicating each native row for the model mean.
    if common:
        seen = d.groupby("size").step.transform("nunique")
        count = d.groupby(["size", "ww_role", "ww_block"]).paired.transform("sum")
        d = d.loc[count.eq(len(ESTIMATORS) * seen)]
    d = pd.concat([d, d.assign(ww_role="model")], ignore_index=True)
    points = d.groupby(KEY + META[1:], as_index=False).agg(
        returned=("a", "size"), valid=("a", "count"), n_shifted_harmonic=("tail", "count"),
        n_gram_arithmetic=("rank_w", "count"), tail_sum=("tail", "sum"),
        inverse_sum=("inverse", "sum"), rank_sum=("rank_w", "sum"),
        rank_alpha_sum=("rank_alpha", "sum"))
    points["shifted_harmonic"] = 1 + points.tail_sum / points.inverse_sum.where(points.inverse_sum.gt(0))
    points["gram_arithmetic"] = points.rank_alpha_sum / points.rank_sum.where(points.rank_sum.gt(0))
    points["expected"] = points.ww_role.map(ROLES)
    return points


def _correlations(points, window, support, available):
    index = pd.MultiIndex.from_product([list(ENDS), ESTIMATORS, list(ROLES)], names=KEY)
    out = []
    for method in METHODS:
        ok = points.loc[np.isfinite(points[method])]
        by = ok.groupby(KEY)
        ranks = by[["paloma", method]].rank(method="average")
        ranks -= ranks.groupby([ok[k] for k in KEY]).transform("mean")
        sums = ok[KEY].assign(xx=ranks.paloma**2, yy=ranks[method]**2,
                              xy=ranks.paloma*ranks[method]).groupby(KEY).sum()
        scale = np.sqrt(sums.xx * sums.yy)
        n = by.size()
        rho = (sums.xy / scale.where(scale.gt(0))).where(n.ge(5)).clip(-1, 1)
        table = pd.DataFrame({"rho": rho, "steps": n, "fits": by["n_"+method].sum(),
                              "min_fits": by["n_"+method].min(), "max_fits": by["n_"+method].max()})
        table = table.reindex(index).reset_index()
        for col in ["steps", "fits", "min_fits", "max_fits"]:
            table[col] = table[col].fillna(0).astype(int)
        table["returned_steps"] = table["size"].map(available).fillna(0).astype(int)
        table["planned_steps"] = table["size"].map(
            {s: sum(i >= end * WINDOWS[window] for i in range(1000, end+1, 1000))
             for s, end in ENDS.items()})
        table["planned_fits"] = table.planned_steps * table.ww_role.map(ROLES)
        out.append(table.assign(window=window, support=support, method=method))
    return pd.concat(out, ignore_index=True)


def _display(value):
    if pd.isna(value):
        return "—"
    return "0.000" if value == 0 else f"{value:+.3f}"


def summarize(df, folder, url, run_url):
    """Save numeric data beneath folder and return only a compact publication summary."""
    d = _prepare(df)
    pts, stats = [], []
    for window, fraction in WINDOWS.items():
        subset = d.loc[d.step.ge(d["size"].map(ENDS) * fraction)]
        available = subset.groupby("size").step.nunique()
        for support in ["available", "common"]:
            p = _points(subset, support == "common")
            pts.append(p.assign(window=window, support=support))
            stats.append(_correlations(p, window, support, available))
    points = pd.concat(pts, ignore_index=True)
    correlations = pd.concat(stats, ignore_index=True)
    medians = correlations.groupby(["window", "support", "method", "ww_estimator", "ww_role"],
                                    as_index=False).rho.agg(
        median="median", measured="count", positive=lambda x: (x > 0).sum(),
        zero=lambda x: (x == 0).sum(), negative=lambda x: (x < 0).sum())
    points.to_csv(folder / "checkpoint_means.csv", index=False)
    correlations.to_csv(folder / "correlations.csv", index=False)
    medians.to_csv(folder / "medians.csv", index=False)

    lines = ["# Pico · α and Paloma perplexity", "",
             f"[Full measurements and tables]({url}) · [Collection run]({run_url})", "",
             "Each coefficient is a within-size Spearman ρ over the last quarter of training. "
             "Positive ρ means lower α tends to coincide with lower perplexity. "
             "Each size contributes one coefficient to the median.", "",
             "| Size | Snapshots with rows | Primary post-init steps | Late steps |",
             "|---|---:|---:|---:|"]
    for size, end in ENDS.items():
        total = df.loc[df["size"].eq(size), "revision"].nunique() if len(df) else 0
        steps = d.loc[d["size"].eq(size), "step"].unique()
        late = sum(steps >= .75 * end)
        lines.append(f"| {size.title()} | {total}/{end//1000+2} | {len(steps)}/{end//1000} | {late}/32 |")
    lines += ["", "Published Paloma scores are reused. Step zero and alternate 50k saves are "
              "excluded from trends. A dash means fewer than five valid points or a constant series. "
              "Each cell gives ρ and the number of paired steps. Fit counts cover the three sizes.", ""]
    late = correlations.loc[correlations.window.eq("last_quarter")]
    for estimator in ESTIMATORS:
        lines += [f"## {estimator}", "",
                  "The first three columns use the shifted harmonic mean weighted by k/N. "
                  "Common uses the same matrices across all returned late steps and both estimators. "
                  "Gram uses the arithmetic mean weighted by Gram effective rank.", "",
                  "| Role | Tiny | Small | Medium | Median | Positive | Valid fits | Common median | Gram median |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for role in ROLES:
            group = late.loc[late.ww_estimator.eq(estimator) & late.ww_role.eq(role)]
            base = group.loc[group.method.eq(METHODS[0]) & group.support.eq("available")].set_index("size")
            common = group.loc[group.method.eq(METHODS[0]) & group.support.eq("common"), "rho"]
            gram = group.loc[group.method.eq(METHODS[1]) & group.support.eq("available"), "rho"]
            cells = [f"{_display(base.at[s, 'rho'])} ({base.at[s, 'steps']})" for s in ENDS]
            cells.extend([_display(base.rho.dropna().median()), f"{(base.rho > 0).sum()}/{base.rho.count()}",
                          f"{base.fits.sum()}/{base.planned_fits.sum()}", _display(common.dropna().median()),
                          _display(gram.dropna().median())])
            lines.append("| " + " | ".join([role] + cells) + " |")
        lines.append("")
    lines += ["The archive includes full post-initialization and final-sixth windows, "
              "per-checkpoint means and fit coverage. Correlations describe training trajectories. "
              "Shared trends with training time can produce high correlations.", ""]
    return "\n".join(lines)
