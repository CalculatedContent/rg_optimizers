"""Audit and aggregate the matrix-level bootstrap. Usage: python report.py manifest.csv results report"""
import argparse
import os
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

METHODS = ["MLE", "Slope_MP", "Silverstein"]
DISPLAY = {"MLE": "MLE", "Slope_MP": "Slope MP", "Silverstein": "Silverstein"}
GROUPS = ["VGG", "SETOL", "Fashion", "SGDM", "AdamW", "Muon"]
DECISIONS = ["pass", "fail", "unresolved", "unavailable"]
METRICS = ["alpha", "alpha_sd", "k", "tail_energy", "tail_fraction", "ks", "common_ks",
           "loglog_rmse", "loglog_linear_rmse", "r2", "p_lower", "p_upper", "mc_lower", "mc_upper"]
COUNTS = ["requested", "valid", "exceed"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(manifest, results):
    meta = pd.read_csv(manifest, dtype={"id": str})
    require(len(meta) and meta.id.notna().all() and meta.id.is_unique, "Check manifest IDs")
    files = sorted(results.rglob("metrics.csv"))
    require(files, f"No metrics.csv files in {results}")
    df = pd.concat([pd.read_csv(f, dtype={"id": str}) for f in files], ignore_index=True)
    needed = set(["id", "method", "status", "decision", "bound"] + METRICS + COUNTS)
    require(needed <= set(df), f"Missing fields {sorted(needed-set(df))}")
    actual = pd.MultiIndex.from_frame(df[["id", "method"]])
    expected = pd.MultiIndex.from_product([meta.id, METHODS])
    require(actual.is_unique, f"Duplicate results {actual[actual.duplicated()].tolist()[:5]}")
    missing, extra = expected.difference(actual), actual.difference(expected)
    require(not len(missing) and not len(extra),
            f"Missing {len(missing)} {missing.tolist()[:5]}, unexpected {len(extra)} {extra.tolist()[:5]}")
    for col in METRICS + COUNTS:
        df[col] = pd.to_numeric(df[col], errors="raise")
    require(df.decision.isin(DECISIONS).all(), "Unknown decision")
    ok = df.status.eq("ok")
    require(ok.eq(df.decision.ne("unavailable")).all(), "Status conflicts with decision")
    require((df[COUNTS].notna() & (df[COUNTS] % 1 == 0)).all().all(), "Noninteger bootstrap count")
    df[COUNTS] = df[COUNTS].astype("int64")
    b, v, e = (df[c] for c in COUNTS)
    require(((0 <= e) & (e <= v) & (v <= b) & (b.gt(0) == ok)).all(), "Invalid resample counts")
    for key, num in [("p_lower", e + 1), ("p_upper", e + 1 + b - v)]:
        require(df.loc[~ok, key].isna().all(), "Unavailable fits must omit p-values")
        require(np.allclose(df.loc[ok, key], num[ok] / (b[ok] + 1), atol=1e-8, rtol=1e-6),
                f"Inconsistent {key}")
    require(np.isfinite(df.loc[ok, "alpha"]).all(), "Missing tested alpha")
    df["tested"] = ok
    df["matched"] = ok.groupby(df.id).transform("all")
    df["missing_refits"] = b - v
    df["p_exact"] = df.p_lower.where(ok & b.eq(v))
    df = meta.merge(df, on="id", how="left", validate="one_to_many", suffixes=("", "_result"))
    df["projection"] = df.layer.str.extract(r'(?:^|[._/])([KQ])(?:\.weight)?$', expand=False)
    return df.sort_values(["group", "cohort", "id", "method"]).reset_index(drop=True)


def summarize(df, dims, matched=False):
    if matched:
        df = df[df.matched]
    keys = dims + ["method"]
    rows = []
    for key, block in df.groupby(keys, sort=False, dropna=False):
        row = dict(zip(keys, key))
        tested = block[block.tested]
        row.update(total=len(block), tested=len(tested), matched=int(block.matched.sum()))
        for d in DECISIONS:
            row[d] = int(block.decision.eq(d).sum())
        row["pass_fraction_tested"] = row["pass"] / len(tested) if len(tested) else np.nan
        for name in COUNTS + ["missing_refits"]:
            row[name] = int(block[name].sum())
        for name in METRICS + ["p_exact"]:
            x = tested[name].dropna()
            row["n_" + name] = len(x)
            row["median_" + name] = x.median() if len(x) else np.nan
        row["mean_alpha"] = tested.alpha.mean()
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=keys + ["total", "tested", "matched"] + DECISIONS)
    order = {name: i for i, name in enumerate(GROUPS + METHODS)}
    return pd.DataFrame(rows).sort_values(["group", "method"], key=lambda x: x.map(order), kind="stable")


def paired(df):
    # Pair by matrix before differencing to preserve the within-matrix contrast.
    out = []
    for group, d in df[df.matched].groupby("group"):
        for metric in ["common_ks", "loglog_rmse", "loglog_linear_rmse", "alpha", "alpha_sd", "tail_energy", "tail_fraction"]:
            wide = d.pivot(index="id", columns="method", values=metric)[METHODS].dropna()
            for right, left in combinations(METHODS, 2):
                change = wide[left] - wide[right]
                out.append(dict(group=group, metric=metric, first=left, second=right, n=len(change),
                                median_first_minus_second=change.median() if len(change) else np.nan,
                                smaller=int((change < 0).sum()), equal=int((change == 0).sum()),
                                larger=int((change > 0).sum())))
    return pd.DataFrame(out, columns=["group", "metric", "first", "second", "n",
                                     "median_first_minus_second", "smaller", "equal", "larger"])


def graph(summary, path):
    colors = ["#087F73", "#C85A38", "#E6B34A", "#C9D2DD"]
    labels = ["Pass", "Reject", "Unresolved", "Unavailable"]
    groups = list(summary.group.unique())
    nr = (len(groups) + 1) // 2
    fig, axes = plt.subplots(nr, 2, squeeze=False, figsize=(13, 2.45 * nr + 1.9))
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, group in zip(axes.flat, groups):
        s = summary[summary.group == group].set_index("method").loc[METHODS]
        n = int(s.total.iloc[0])
        ax.set_axis_on()
        y = np.arange(3)
        bottom = np.zeros(3)
        for decision, color in zip(DECISIONS, colors):
            vals = s[decision].to_numpy()
            ax.barh(y, vals, left=bottom, color=color, height=.62, edgecolor="white", linewidth=.5)
            bottom += vals
        for i, (_, r) in enumerate(s.iterrows()):
            ax.text(n * 1.035, i, f"{int(r['pass'])}/{int(r.tested)}    ·    {int(r.unavailable)} missing",
                    ha="left", va="center", fontsize=10, color="#193448")
        ax.set_ylim(2.55, -.55)
        ax.set_xlim(0, n * 1.73)
        ax.set_yticks(y, [DISPLAY[m] for m in METHODS], fontsize=10)
        ax.set_xticks([])
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        ax.set_title(f"{group}   ·   {n} matrices", loc="left", fontsize=12, weight="bold", color="#193448")
    fig.subplots_adjust(left=.098, right=.992, bottom=.76 / fig.get_figheight(),
                        top=1 - 1.18 / fig.get_figheight(), wspace=.34, hspace=.58)
    fig.text(.025, 1-.31/fig.get_figheight(), "Power-law bootstrap decisions by model group",
             fontsize=17, weight="bold", color="#193448")
    fig.text(.025, 1-.59/fig.get_figheight(),
             "Labels give passes / tested matrices and missing fits. Each bar spans the full group. The nominal threshold is 5%.",
             fontsize=11, color="#334D60")
    fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(colors, labels)], loc="lower center",
               ncol=4, frameon=False, bbox_to_anchor=(.5, .23 / fig.get_figheight()))
    fig.text(.5, .09/fig.get_figheight(), "A pass means the test did not reject the fitted tail. Silverstein uses a population-based proxy.",
             color="#334D60", ha="center", fontsize=10)
    fig.savefig(path, dpi=175, facecolor="white", bbox_inches="tight", pad_inches=.22)
    plt.close(fig)


def fmt(x):
    return "—" if pd.isna(x) else f"{x:.4g}"


def table(summary):
    lines = ["| Group | Method | Pass / tested | Reject | Unresolved | Missing | α | α SD | p bounds | Common KS | Log-log RMSE | Tail energy fraction |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for _, r in summary.iterrows():
        lo, hi = fmt(r.median_p_lower), fmt(r.median_p_upper)
        p = lo if lo == hi else f"{lo}–{hi}"
        lines.append(f"| {r.group} | {DISPLAY[r.method]} | {r['pass']}/{r.tested} | {r.fail} | {r.unresolved} | "
                     f"{r.unavailable} | {fmt(r.median_alpha)} | {fmt(r.median_alpha_sd)} | {p} | "
                     f"{fmt(r.median_common_ks)} | {fmt(r.median_loglog_rmse)} | {fmt(r.median_tail_energy)} |")
    return "\n".join(lines) if len(summary) else "No matrices had all three tests available."


def main(manifest, results, out):
    df = load(manifest, results)
    out.mkdir(parents=True, exist_ok=True)
    df[df.selection.eq("fallback_final")].to_csv(out / "final_only.csv", index=False)
    df = df[~df.selection.eq("fallback_final")].copy()
    summary = summarize(df, ["group"])
    matched = summarize(df, ["group"], True)
    kq = df[df.projection.isin(["K", "Q"])]
    for name, frame in [
            ("matrix_results", df), ("summary", summary), ("matched_summary", matched),
            ("cohort_summary", summarize(df, ["group", "cohort"])),
            ("matched_cohort_summary", summarize(df, ["group", "cohort"], True)),
            ("paired_differences", paired(df)), ("kq_detail", kq),
            ("kq_summary", summarize(kq, ["group", "cohort", "run", "seed", "step", "projection"])),
            ("matched_kq_summary", summarize(kq, ["group", "cohort", "run", "seed", "step", "projection"], True))]:
        frame.to_csv(out / f"{name}.csv", index=False)
    graph(summary, out / "pass_counts.png")
    body = f"""# Power-law bootstrap results

Final-only SETOL fallbacks are excluded and listed separately. Each matrix uses a shared MLE-generated null for paired comparisons across estimators.

The analysis covers {df.id.nunique():,} matrices. All three methods returned a test for {df.loc[df.matched, 'id'].nunique():,} matrices.
Of {df.requested.sum():,} requested refits, {df.valid.sum():,} returned valid results and {df.missing_refits.sum():,} were unresolved.

## All available tests

{table(summary)}

## Same matrices across all three methods

{table(matched)}

## Interpretation

- Pass means the test did not reject the fitted power-law tail at the nominal 5% threshold. Missing means no test was available. Tested counts include unresolved decisions.
- Each numeric diagnostic is the median of available matrix values. The p bounds are the medians of the lower and upper bounds from failed refits. The matrix file reports the Monte Carlo bounds separately. The α SD column summarizes the bootstrap spread of fitted exponents.
- MLE uses the Thamm procedure. Slope MP tests above the larger of the fitted onset and upper bulk edge. Silverstein uses its population fraction and exponent as a proxy in a direct empirical-tail KS test. This does not calibrate the native Silverstein CDF.
- Common KS and log-log RMSE use each estimator’s selected tail. Matching fixes the matrices, while the selected modes can differ. The paired differences use only matrices with all three values for each diagnostic.
- Counts are descriptive. Layers within a model share trained weights and these tests use no multiple-testing adjustment. The K and Q summaries report unweighted means and medians by run and projection.
"""
    (out / "summary.md").write_text(body + "\n![Pass counts](pass_counts.png)\n", encoding="utf-8")
    print(body)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as stream:
            stream.write(body + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["manifest", "results", "output"]:
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    main(args.manifest, args.results, args.output)
