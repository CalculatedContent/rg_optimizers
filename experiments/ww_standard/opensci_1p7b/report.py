"""Audit local returns and report each Open-Sci 1.7B run independently. Never fetch models."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import run
from audit import _check_record, _check_matrices

OUT = Path("release/results")
ROLES = ["K", "Q", "V", "O", "gate", "up", "down", "token_embedding"]
SCOPES = ROLES + ["K+Q", "projections", "native"]
EST = {"Slope-MP": "#096F77", "MLE": "#AA481E"}
TAIL = "k_over_N_shifted_harmonic"
GRAM = "gram_effective_rank"
GRID = np.arange(2000, 72001, 2000)


def averages(raw):
    """k/N uses the larger tensor dimension. The tied token matrix occurs once."""
    usable = raw.status.eq("success") & np.isfinite(raw.alpha) & raw.alpha.gt(1)
    a = raw.alpha.where(usable)
    k = raw.num_pl_spikes.where(usable & raw.num_pl_spikes.between(1, raw.N))
    r = raw.gram_effective_rank.where(usable)
    w = k / raw.N
    late = raw.step.between(60000, 72000) & raw.tag.ne("main")
    n = raw.loc[late, "step"].nunique()
    def fixed(v):
        identity = [raw.ww_estimator, raw.ww_role, raw.ww_block]
        return v.where(late & (late & v.notna()).groupby(identity).transform("sum").eq(n))
    f, g = fixed(w), fixed(r)
    key = ["dataset", "tag", "step", "ppl", "estimator", "scope"]
    z = pd.DataFrame(dict(dataset=raw.dataset, tag=raw.tag, step=raw.step,
                          ppl=raw.ppl, estimator=raw.ww_estimator, scope=raw.ww_role,
                          expected=1, successful_fits=usable.astype(int), tail_fits=k.notna().astype(int),
                          missing_erg=(~np.isfinite(raw.ERG_gap)).astype(int),
                          traps=raw.num_traps, a=a, loga=np.log(a), k=k, kden=k/(a-1),
                          w=w, wa=w*a, wlog=w*np.log(a), wden=w/(a-1), r=r, ra=r*a,
                          fixed_n=f.notna().astype(int), fixed_rank_n=g.notna().astype(int),
                          f=f, fden=f/(a-1), g=g, ga=g*a))
    z = pd.concat([z, z[z.scope.isin(["K", "Q"])].assign(scope="K+Q"),
                   z[z.scope.ne("token_embedding")].assign(scope="projections"),
                   z.assign(scope="native")])
    t = z.groupby(key, sort=False).sum(min_count=1)
    m = t[["expected", "successful_fits", "tail_fits", "missing_erg", "traps", "fixed_n", "fixed_rank_n"]].copy()
    m["arithmetic"] = t.a / t.successful_fits
    m["geometric"] = np.exp(t.loga / t.successful_fits)
    m[GRAM] = t.ra / t.r
    m["k_over_N_arithmetic"] = t.wa / t.w
    m["k_over_N_geometric"] = np.exp(t.wlog / t.w)
    m[TAIL] = 1 + t.w / t.wden
    m["k_shifted_harmonic"] = 1 + t.k / t.kden
    m["fixed_" + TAIL] = 1 + t.f / t.fden
    m["fixed_" + GRAM] = t.ga / t.g
    m = m.reset_index()
    m.loc[~(m.step.between(60000, 72000) & m.tag.ne("main")), ["fixed_n", "fixed_rank_n"]] = np.nan
    return m


def late_correlations(m):
    def rho(v):
        if len(v) >= 3 and min(v.nunique()) > 1:
            return float(spearmanr(v.iloc[:, 0], v.ppl).statistic)
        return np.nan
    rows = []
    for (dataset, est, role), s in m.groupby(["dataset", "estimator", "scope"]):
        t = s[s.step.between(60000, 72000) & s.tag.ne("main")]
        for method in [TAIL, GRAM, "k_shifted_harmonic", "k_over_N_arithmetic", "arithmetic"]:
            for prefix in (["", "fixed_"] if method in (TAIL, GRAM) else [""]):
                v = t[[prefix + method, "ppl"]].dropna()
                loo = [rho(v.drop(i)) for i in v.index] if len(v) >= 4 else []
                loo = [x for x in loo if np.isfinite(x)]
                rows.append(dict(dataset=dataset, estimator=est, scope=role, method=method,
                                 support="fixed" if prefix else "available", n=len(v), rho=rho(v),
                                 omit_one_min=min(loo, default=np.nan), omit_one_max=max(loo, default=np.nan)))
    return pd.DataFrame(rows)


def figure(name, label, m, trends, raw, pdf):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.2), layout="constrained")
    fig.suptitle(f"Open-Sci 1.7B   /   {label}", fontsize=20, weight="bold")
    ppl, alpha, bar, blocks = axes.ravel()
    seq = m[m.tag.ne("main") & m.scope.eq("native")]
    for ax, title in [(ppl, "WikiText-2 test perplexity"), (alpha, "Whole model α  ·  k/N shifted harmonic")]:
        ax.set(title=title, xlabel="Training step (thousands)", xlim=(0, 74))
    p = seq.drop_duplicates("step").set_index("step").ppl.reindex(GRID)
    ppl.plot(GRID/1000, p, ".-", color="#225389")
    loc = np.arange(len(SCOPES))
    for j, (est, color) in enumerate(EST.items()):
        a = seq[seq.estimator.eq(est)].set_index("step")[TAIL].reindex(GRID)
        alpha.plot(GRID/1000, a, ".-", color=color, label=est)
        t = trends[(trends.method == TAIL) & (trends.estimator == est) &
                   (trends.support == "fixed")].set_index("scope").reindex(SCOPES)
        x = loc + (j-.5)*.39
        bar.bar(x, t.rho, width=.36, color=color, label=est)
        bar.vlines(x, t.omit_one_min, t.omit_one_max, color="#132030", lw=1.6)
    bar.set(title=f"Late α vs. perplexity  ·  fixed matrices  ·  {int(p.loc[60000:].count())}/7 saves",
            ylabel="Spearman ρ", ylim=(-1.08, 1.08),
            xlabel="Whiskers span leave-one-checkpoint-out estimates")
    bar.set_xticks(loc, ROLES[:7]+["Token", "K+Q", "Blocks", "Model"], rotation=28)
    bar.axhline(0, color="#233448", lw=1)
    s = raw[raw.tag.eq("main") & raw.ww_estimator.eq("Slope-MP")]
    blocks.set(xlabel="Transformer block", ylabel="Slope-MP α", title="Released model  ·  keys and queries")
    if s.empty:
        blocks.text(.5, .5, "Release unavailable", ha="center", transform=blocks.transAxes)
    else:
        for role, color in [("K", "#225389"), ("Q", "#AA481E")]:
            q = s[s.ww_role.eq(role)].sort_values("ww_block")
            good = q.status.eq("success") & np.isfinite(q.alpha) & q.alpha.gt(1)
            blocks.plot(q.ww_block, q.alpha.where(good), "o-", label=role, color=color, ms=4)
        blocks.legend(ncol=2)
    for ax in (alpha, bar):
        ax.legend(ncol=2, fontsize=9, loc="best")
    for ax in axes.ravel():
        ax.grid(axis="y", alpha=.20)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    fig.savefig(folder/"overview.jpg", dpi=155, pil_kwargs={"quality":92})
    pdf.savefig(fig)
    plt.close(fig)


def report():
    plans = run.plans()
    (OUT/"averages").mkdir(parents=True, exist_ok=True)
    scores, frames, gaps, links, seen = [], [], [], [], set()
    for name, pins in plans.items():
        src = run.PLAN["series"][name]
        label, parts = src["label"], []
        for item in src.get("unavailable", []):
            gaps.append((label, item["tag"], item.get("reason", "Unavailable from publisher")))
        for i, pin in enumerate(pins):
            path = Path("out") / name / str(i)
            if not (path/"record.json").is_file() or not (path/"metrics.parquet").is_file():
                gaps.append((label, pin["tag"], "Missing measurement"))
                continue
            rec = json.loads((path/"record.json").read_text())
            loss, ppl = _check_record(pin, rec)
            df = pd.read_parquet(path/"metrics.parquet")
            flags = _check_matrices(rec, df)
            r = rec["checkpoint"]
            if r["tensor_sha256"] in seen:
                raise ValueError(f"Duplicate model state at {path}")
            seen.add(r["tensor_sha256"])
            step = src["release_step"] if pin["tag"] == "main" else pin["step"]
            meta = dict(dataset=label, step=step, tag=pin["tag"], ppl=ppl)
            scores.append(dict(**meta, loss=loss, flagged=flags, targets=rec["scores"]["test"]["targets"],
                               repo=r["repo"], revision=r["sha"], tensor_sha256=r["tensor_sha256"],
                               weights_sha256=r["weights_sha256"]))
            parts.append(df.assign(**meta))
        if parts:
            frames.append((name, label, pd.concat(parts, ignore_index=True)))
            links.append(f"- [{label}]({name}/overview.jpg) · {len(parts)}/{len(pins)} pinned saves")
    pd.DataFrame(gaps, columns=["dataset", "tag", "reason"]).to_csv(OUT/"gaps.csv", index=False)
    if not frames:
        raise ValueError("No audited checkpoints")
    pd.DataFrame(scores).to_csv(OUT/"scores.csv", index=False)
    ms, ts = [], []
    with PdfPages(OUT/"averages/averages.pdf") as pdf:
        for name, label, raw in frames:
            m = averages(raw)
            t = late_correlations(m)
            figure(name, label, m, t, raw, pdf)
            ms.append(m)
            ts.append(t)
    means = pd.concat(ms, ignore_index=True)
    means.to_csv(OUT/"means.csv", index=False)
    pd.concat(ts).to_csv(OUT/"late_correlations.csv", index=False)
    model = means[means.scope.eq("native")]
    model.to_csv(OUT/"averages/model_alpha.csv", index=False)
    keys = ["dataset", "estimator"]
    rel = means[means.tag.eq("main")]
    ladder = rel[rel.scope.eq("native")].set_index(keys).copy()
    for scope in ("K", "Q", "K+Q"):
        v = rel[rel.scope.eq(scope)].set_index(keys)
        ladder[scope], ladder[scope+"_fits"] = v[GRAM], v.successful_fits
    ladder["size"] = "1.7B"
    ladder = ladder.reset_index()
    ladder.to_csv(OUT/"ladder_releases.csv", index=False)
    text = [
        "# Open-Sci 1.7B trajectories", "",
        f"{len(scores)} of {sum(map(len, plans.values()))} pinned checkpoints passed the audit. "
        f"Each scored 16,384 WikiText-2 test targets before both WeightWatcher 0.9.5 fits on 169 matrices. "
        f"See [coverage gaps](gaps.csv) for absent releases or measurements.", "",
        "[Scores](scores.csv) · [Releases](ladder_releases.csv) · [Averages and fit counts](means.csv) · "
        "[Late correlations](late_correlations.csv) · [All figures](averages/averages.pdf)", "",
        "The figures use 1 + Σw / Σ[w/(α−1)] with w = k/N, where N is the larger dimension. "
        "Release K, Q and K+Q columns use Gram effective-rank weights. A successful fit requires a finite α above one. "
        "A missing ERG diagnostic is counted separately. The tied token matrix enters once.", "",
        "Each run has its own Spearman correlations over available numbered steps from 60k through 72k. "
        "Fixed membership retains the same eligible matrices throughout this window, separately by estimator and method. "
        "Whiskers show sensitivity to removing one checkpoint. Missing values remain blank. "
        "Releases are excluded from training curves and correlations.", "", *links]
    (OUT/"README.md").write_text("\n".join(text)+"\n")


if __name__ == "__main__":
    report()
