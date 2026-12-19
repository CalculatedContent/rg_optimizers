"""Describe agreement on repeated Muon checkpoint measurements."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

REFS = {"slope": "Slope MP", "mle": "MLE", "silver": "Silverstein",
        "grid_alpha": "AD grid"}
EST = ["lookup", "lookup12"]
PHASES = {"near_best": "Near minimum", "is_best": "Best measured",
          "late": "Late window", "is_final": "Final weights"}
KEY = ["panel", "arm", "block", "role"]
BANDS = ["<2", "2–<3", "3–<4", "4+"]
INK = "#162F4C"


def _pairs(d):
    cols = ["step", "val_ppl", "weight_sha256", "distance", "slope_k", "silver_k",
            *EST, *REFS]
    p = d.loc[d.is_best, KEY + cols].merge(
        d.loc[d.is_final, KEY + cols], how="outer", on=KEY,
        suffixes=("_best", "_final"), validate="one_to_one", indicator="available")
    p["view"] = np.where(p.role == "QKV", "packed", "split")
    p["distinct_steps"] = p.available.eq("both") & p.step_best.ne(p.step_final)
    for c in cols:
        if c != "weight_sha256":
            p[c + "_change"] = p[c + "_final"] - p[c + "_best"]
    for ref in REFS:
        for est in EST:
            p[f"{est}_vs_{ref}_absolute_error_change"] = (
                (p[est + "_final"] - p[ref + "_final"]).abs()
                - (p[est + "_best"] - p[ref + "_best"]).abs())
    return p


def _metrics(d):
    frames = []
    for phase in ["all", *PHASES]:
        x = d if phase == "all" else d[d[phase]]
        frames.append(x.assign(phase=phase))
    a = pd.concat(frames, ignore_index=True)
    a["view"] = np.where(a.role == "QKV", "packed", "split")
    a["group"] = "all"
    by_arm = a.copy()
    a["arm"] = "all"
    split = a[a["view"].eq("split")]
    rows = pd.concat([a, by_arm, split.assign(group=split.role),
                      split.assign(group=np.where(split.role.isin(["up", "down"]),
                                                  "MLP", "attention"))], ignore_index=True)
    keys = ["panel", "view", "phase", "arm", "group"]
    cols = ["weight_sha256", *keys]
    results = []
    for est in EST:
        for ref in REFS:
            e = rows[est] - rows[ref]
            z = rows[cols].assign(pred=rows[est], ref=rows[ref], error=e, ae=e.abs(),
                                  constant2_ae=(rows[ref] - 2).abs().where(e.notna()),
                                  constant2_hit=(rows[ref] - 2).abs().le(.5 + 1e-12) & e.notna(),
                                  hit03=e.abs().le(.3 + 1e-12),
                                  hit05=e.abs().le(.5 + 1e-12), hit10=e.abs().le(1 + 1e-12))
            for basis in ("all", "ref", "pred"):
                if basis == "all":
                    y = z.assign(band="all")
                else:
                    # Range summaries pool arms. Missing values cannot define a band.
                    y = z[z.arm.eq("all") & z[basis].notna()].copy()
                    y["band"] = pd.cut(y[basis], [-np.inf, 2, 3, 4, np.inf],
                                       labels=BANDS, right=False)
                g = y.groupby(keys + ["band"], observed=True, sort=False)
                s = g.agg(n=("pred", "size"), hashes=("weight_sha256", "nunique"),
                          n_lookup=("pred", "count"), n_ref=("ref", "count"),
                          paired=("error", "count"), mae=("ae", "mean"),
                          bias=("error", "mean"), median_ae=("ae", "median"),
                          constant2_mae=("constant2_ae", "mean"),
                          constant2_hits05=("constant2_hit", "sum"),
                          hits03=("hit03", "sum"), hits05=("hit05", "sum"),
                          hits10=("hit10", "sum")).reset_index()
                results.append(s.assign(estimate=est, reference=ref, basis=basis))
    r = pd.concat(results, ignore_index=True)
    for c in ["n_lookup", "n_ref", "paired"]:
        r[c + "_coverage"] = r[c] / r.n
    for h in ["03", "05", "10"]:
        r["rate" + h] = r["hits" + h] / r.paired.replace(0, np.nan)
        r["yield" + h] = r["hits" + h] / r.n
    r["constant2_rate05"] = r.constant2_hits05 / r.paired.replace(0, np.nan)
    return r


def _atlas(d, out):
    long = d[(d.panel == "long") & (d.role != "QKV")]
    colors = {"Q": "#2563A8", "K": "#CC6800", "V": "#008374",
              "O": "#8A4C99", "up": "#B33A5F", "down": "#58651F"}
    with PdfPages(out / "atlas.pdf") as pdf, plt.rc_context({
            "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
            "axes.titlecolor": INK, "axes.titleweight": "bold", "text.color": INK}):
        for ref, name in REFS.items():
            fig, axes = plt.subplots(2, 2, figsize=(11, 9))
            fig.subplots_adjust(left=.095, right=.96, top=.84, bottom=.14,
                                hspace=.47, wspace=.22)
            fig.text(.06, .94, "Long Muon runs   /   Universal lookup vs " + name,
                     fontsize=19, weight="bold")
            fig.text(.06, .90, "Each dot is a split matrix at one checkpoint. The shaded interval marks ±0.5 around agreement.")
            v = long[[ref, "lookup"]].to_numpy(dtype=float).ravel()
            v = v[np.isfinite(v)]
            lo = min(1, v.min() - .1) if len(v) else 1
            hi = max(4, v.max() + .1) if len(v) else 4
            for ax, (phase, label) in zip(axes.flat, PHASES.items()):
                a = long[long[phase]]
                b = a.dropna(subset=["lookup", ref])
                ax.fill_between([lo, hi], [lo-.5, hi-.5], [lo+.5, hi+.5],
                                color="#EAF0F6")
                ax.plot([lo, hi], [lo, hi], color=INK, lw=.9)
                for role, color in colors.items():
                    sub = b[b.role == role]
                    ax.scatter(sub[ref], sub.lookup, s=13, alpha=.65, color=color,
                               linewidths=0, label=role, rasterized=True)
                err = (b.lookup - b[ref]).abs()
                score = (f"MAE {err.mean():.2f}   ·   {err.le(.5+1e-12).mean():.0%} within 0.5"
                         if len(b) else "No paired estimates")
                ax.set_title(f"{label}   ·   {len(b):,}/{len(a):,} paired", loc="left", pad=17)
                ax.text(0, 1.02, score, transform=ax.transAxes, fontsize=9)
                ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel=name + " α", ylabel="Lookup α")
            fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center",
                       bbox_to_anchor=(.5, .045), ncol=6, frameon=False)
            fig.text(.5, .026, "Scores use paired estimates. Phases may overlap. These repeated measurements share one seed and have no known true α.",
                     ha="center", fontsize=9)
            pdf.savefig(fig)
            plt.close(fig)


def make(df, outpath):
    d = df.copy()
    if d.duplicated(KEY + ["step"]).any():
        raise ValueError("Duplicate arm, checkpoint, block and role")
    for c in [*REFS, *EST, "distance", "val_ppl", "slope_k", "silver_k"]:
        d[c] = pd.to_numeric(d[c], errors="raise").astype(float).replace([np.inf, -np.inf], np.nan)
    p = _pairs(d)
    p.to_csv(outpath / "pair_changes.csv", index=False)
    metrics = _metrics(d)
    metrics.to_csv(outpath / "metrics.csv", index=False)
    _atlas(d, outpath)
    lines = ["# Universal lookup on Muon checkpoints", "",
             "The comparison measures agreement with fitted exponents. Trained weights have no known true α.",
             "Repeated checkpoints share layers and one seed. The observation counts therefore overstate the number of independent replications.",
             "The split view counts Q, K, V, O and both MLP matrices. Packed QKV is an alternative view.",
             "", "| Panel | View | Arms | Checkpoints across arms | Observations | Distinct weight hashes |",
             "|---|---|---:|---:|---:|---:|"]
    for (panel, packed), group in d.groupby(["panel", d.role.eq("QKV")]):
        steps = group[["arm", "step"]].drop_duplicates()
        lines.append(f"| {panel} | {'packed' if packed else 'split'} | {group.arm.nunique()} | "
                     f"{len(steps)} | {len(group)} | {group.weight_sha256.nunique()} |")
    lines.extend(["", "## Long Muon checkpoints", "",
                  "The table gives validation perplexity where available. Window counts refer to checkpoints.",
                  "", "| Arm | Best step | Best PPL | Final step | Final PPL | Near minimum | Late |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for arm, g in d[d.panel == "long"].groupby("arm"):
        checkpoints = g.drop_duplicates("step")
        cells = [str(arm)]
        for flag in ["is_best", "is_final"]:
            selected = checkpoints[checkpoints[flag]]
            cells.append(str(selected.step.iloc[0]) if len(selected) else "—")
            ppl = selected.val_ppl.mean()
            cells.append(f"{ppl:.4f}" if np.isfinite(ppl) else "—")
        cells.extend([str(checkpoints.near_best.sum()), str(checkpoints.late.sum())])
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "## Long Muon runs against Slope MP", "",
                  "Each row uses the single-shuffle lookup. Windows can overlap. The best checkpoint minimizes observed validation perplexity. Final weights may lack a perplexity measurement.",
                  "", "| Phase | Group | Lookup / total | Paired | MAE | Bias | ±0.3 | ±0.5 | ±1 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    m = metrics.query("panel == 'long' and view == 'split' and arm == 'all' and "
                      "basis == 'all' and estimate == 'lookup' and reference == 'slope'")
    for phase, label in PHASES.items():
        for s in m[(m.phase == phase) & m.group.isin(["all", "MLP", "attention"])].itertuples():
            scores = (f"{s.mae:.3f} | {s.bias:+.3f} | {s.rate03:.1%} | {s.rate05:.1%} | {s.rate10:.1%}"
                      if s.paired else "— | — | — | — | —")
            lines.append(f"| {label} | {s.group} | {s.n_lookup}/{s.n} | {s.paired} | {scores} |")
    a = p[(p.panel == "long") & (p["view"] == "split") & p.distinct_steps]
    delta = a.lookup_vs_slope_absolute_error_change.dropna()
    lines.extend(["", "## Change from best to final", "",
                  f"Of {len(a)} split layer pairs from different steps, {len(delta)} have both estimates at both steps."])
    if len(delta):
        lines.append(f"Their mean change in absolute disagreement is {delta.mean():+.3f} α units. Negative values indicate closer agreement.")
    lines.extend(["", "## Reading the files", "",
                  "- metrics.csv reports one-shuffle lookup and twelve-shuffle sensitivity separately against each reference. Basis ref bins the reference and pred bins the prediction. Each band includes its lower endpoint.",
                  "- n counts eligible observations in that slice. Coverage uses n. Bias averages lookup minus reference. MAE and hit rates use paired estimates. Yield divides hits by n and counts abstentions as misses.",
                  "- pair_changes.csv matches panel, arm, block and role. Changes equal final minus best. Check distinct_steps before interpreting changes.",
                  "- atlas.pdf displays paired estimates for each reference on long runs. The shorter grid runs appear separately in both CSV files.", ""])
    (outpath / "summary.md").write_text("\n".join(lines), encoding="utf-8")
