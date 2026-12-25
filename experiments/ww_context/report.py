"""Audit a fixed direct-alpha study, retaining every planned checkpoint."""
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter, NullFormatter
import numpy as np
import pandas as pd
from contextprobe import validate_context

EST = ("MLE", "Slope-MP")
GROUP = {"KQ": {"K", "Q"}, "K": {"K"}, "Q": {"Q"}, "all": None}
METHOD = ("erank", "arithmetic")
COLORS = ("#265DA7", "#03786F")


def need(ok, issue):
    if not ok:
        raise ValueError(issue)


def digest(x):
    return isinstance(x, str) and re.fullmatch(r"[0-9a-f]{64}", x)


def audit_score(r, p):
    need(r.get("preflight", "passed") == "passed" and r.get("context", 256) == 256,
         "test preflight or context mismatch")
    test = r["test"]
    nll = test["nll"]
    need(test["targets"] == 16384 and len(nll) == 64, "target or window count")
    need(all(math.isfinite(x) and x >= 0 for x in nll), "invalid window NLL")
    loss = math.fsum(nll) / 16384
    need(math.isclose(loss, test["loss"], rel_tol=1e-8), "NLL / loss mismatch")
    need(math.isclose(math.exp(loss), test["ppl"], rel_tol=1e-8), "loss / PPL mismatch")
    need(digest(test["target_sha"]) and digest(test["labels_sha"]), "input or label digest")
    if "window_starts" in test:
        starts = test["window_starts"]
        need(len(starts) == 64 and min(starts) >= 0 and min(np.diff(starts)) >= 257,
             "window coverage")
    need(digest(r.get("weight_sha256")), "weight digest")
    if p.get("weight_sha256"):
        need(r["weight_sha256"] == p["weight_sha256"], "weight hash differs from plan")
    return loss, math.exp(loss), (test["target_sha"], test["labels_sha"])


def audit_matrices(r, path):
    n = r["n_layers"]
    need(type(n) is int and n > 0, "missing layer count")
    roles = {"K", "Q", "V", "O", "up", "down"}
    if r["family"].lower() == "smollm2":
        roles.add("gate")
    expected = {(i, k) for i in range(n) for k in roles}
    d = pd.read_csv(path / "metrics.csv")
    need(r.get("rows", len(d)) == len(d), "row count mismatch")
    for col, key in [("run_step","step"), ("run_sha","sha"), ("run_model","model")]:
        if col in d:
            need(d[col].eq(r[key]).all(), "wrong metrics " + key)
    idx = ["block", "role"]
    need(not d.duplicated(idx + ["estimator"]).any(), "duplicate (block, role, estimator)")
    need(set(d.estimator) == set(EST), "estimator list")
    for col in ["alpha", "gram_effective_rank"]:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    aa, ab = [d[d.estimator == key].set_index(idx).sort_index() for key in EST]
    need(set(aa.index) == set(ab.index) == expected, "projection coverage mismatch")
    w = aa.gram_effective_rank.to_numpy()
    need(np.allclose(w, ab.gram_effective_rank, equal_nan=True), "rank disagreement")
    values = np.column_stack([w, aa.alpha, ab.alpha])
    good = np.isfinite(values).all(axis=1) & (w > 0) & (values[:,1:] > 1).all(axis=1)
    for fit in (aa, ab):
        good &= fit["status"].eq("success").to_numpy()
    stats = {}
    for name, subset in GROUP.items():
        keep = np.array([subset is None or role in subset for _, role in aa.index])
        good_sub = keep & good
        stats[name + "_total"] = int(keep.sum())
        stats[name + "_valid"] = int(good_sub.sum())
        for fit in [aa,ab]:
            valid = keep & np.isfinite(w) & (w>0) & fit.status.eq("success").to_numpy() & np.isfinite(fit.alpha.to_numpy()) & (fit.alpha.to_numpy()>1)
            label = fit.estimator.iloc[0]
            stats[f"{name}_{label}_valid"] = int(valid.sum())
            if valid.sum() == keep.sum() and valid.any():
                stats[f"{name}_{label}_own_erank"] = np.average(fit.alpha.to_numpy()[valid], weights=w[valid])
                stats[f"{name}_{label}_own_arithmetic"] = fit.alpha.to_numpy()[valid].mean()
        if good_sub.any():
            for j, estimator in enumerate(EST, 1):
                a = values[good_sub, j]
                stats[f"{name}_{estimator}_erank"] = np.average(a, weights=w[good_sub])
                stats[f"{name}_{estimator}_arithmetic"] = a.mean()
    return stats


def audit(out, plan):
    returns = defaultdict(list)
    other = []
    planned = {(x["repo"], x["step"]) for x in plan}
    need(len(planned) == len(plan) and all(s > 0 for _, s in planned),
         "plan contains duplicate or nonpositive steps")
    for path in sorted((out / "records").glob("*/record.json")):
        try:
            r = json.loads(path.read_text())
            key = r["repo"], r["step"]
            need(key in planned, "unplanned checkpoint")
            returns[key].append((path.parent, r))
        except Exception as e:
            other.append(f"{path.parent.name} ({e})")
    results = []
    weights = defaultdict(list)
    groups = defaultdict(dict)
    for p in plan:
        item = {k: p[k] for k in ["repo", "family", "tag", "step", "sha"]}
        item.update(tokens=p["tokens"], gain_nats=np.nan, loss=np.nan, ppl=np.nan, issue="", weight_sha256="", target_sha="", labels_sha="")
        results.append(item)
        try:
            rows = returns[p["repo"], p["step"]]
            need(len(rows) == 1, "missing return" if not rows else "duplicate returns")
            path, r = rows[0]
            need(all(p[k] == r[k] for k in ["sha", "tag", "family"]), "revision mismatch")
            item["record"] = path.name
            if digest(r.get("weight_sha256")):
                item["weight_sha256"] = r["weight_sha256"]
                weights[(p["repo"], r["weight_sha256"])].append(item)
            if not r.get("test"):
                raise ValueError(r.get("error") or "no test score")
            item["loss"], item["ppl"], signature = audit_score(r, p)
            item["target_sha"], item["labels_sha"] = signature
            if "tokenizer_sha256" in r:
                need(digest(r["tokenizer_sha256"]), "tokenizer digest")
                item["tokenizer_sha256"] = r["tokenizer_sha256"]
            groups[r["repo"]][r["step"]] = (signature+(r.get("tokenizer_sha256"),), item)
            need(not r.get("error"), r.get("error"))
            need(r["tokens"] == p["tokens"], "token count differs from plan")
            item["gain_nats"] = validate_context(r["paired"],r["test"])
            item["improved_windows"] = r["paired"]["improved_windows"]
            item["suffix_ppl_full"] = math.exp(r["paired"]["full_loss"])
            item["suffix_ppl_short"] = math.exp(r["paired"]["short_loss"])
            item["suffix_labels_sha"] = r["paired"]["labels_sha"]
            item.update(audit_matrices(r, path))
        except Exception as e:
            item["issue"] = str(e)[:400] or type(e).__name__
    for dup in weights.values():
        if len(dup) > 1:
            for row in dup:
                row["issue"] = (row["issue"] + " | repeated weights").strip(" |")
    for repo, records in groups.items():
        if len({sig for sig, _ in records.values()}) > 1:
            for sig, row in records.values():
                row["issue"] = (row["issue"] + " | input, label or tokenizer drift").strip(" |")
    df = pd.DataFrame(results, columns=None if results else ["repo", "step", "issue", "ppl"])
    for name in GROUP:
        for field in ["valid", "total"] + [e+"_"+m for e in EST for m in METHOD]:
            if name+"_"+field not in df:
                df[name+"_"+field] = np.nan
        df[name+"_complete"] = df.issue.eq("") & df[name+"_valid"].eq(df[name+"_total"])
    return df.sort_values(["repo", "step"]), other


def summarize(frame, repos):
    rows = []
    for repo in repos:
        z = frame[frame.repo == repo]
        for scope in GROUP:
            q = z[z[scope+"_complete"]]
            for estimator in EST:
                for method in METHOD:
                    alpha = q[f"{scope}_{estimator}_{method}"]
                    ok = len(q) >= 5 and alpha.nunique() > 1 and q.ppl.nunique() > 1
                    rho = alpha.rank().corr(q.ppl.rank()) if ok else np.nan
                    rows.append(dict(repo=repo, scope=scope, estimator=estimator,
                                     method=method, planned=len(z), complete=len(q), spearman_rho=rho))
    return pd.DataFrame(rows, columns=["repo","scope","estimator","method","planned","complete","spearman_rho"])


def plot(frame, repos, dest):
    height = 1.95 + 2.75*max(1, len(repos))
    fig, axes = plt.subplots(max(1, len(repos)), 2, figsize=(10, height), squeeze=False)
    fig.subplots_adjust(left=.12, right=.962, top=1-1.45/height, bottom=.83/height,
                        hspace=.62, wspace=.28)
    fig.text(.035, 1-.34/height, "Mean K + Q α and WikiText-2 test perplexity",
             fontsize=18, color="#152e43", weight="bold")
    fig.text(.035, 1-.65/height, "Dots follow training order. Squares mark the first complete score and diamonds the last.",
             fontsize=11, color="#466172")
    for j, est in enumerate(EST):
        bb = axes[0, j].get_position()
        fig.text((bb.x0+bb.x1)/2,1-1.02/height, est, fontsize=15, color=COLORS[j],
                 weight="bold", ha="center")
    for i, repo in enumerate(repos):
        z = frame[frame.repo==repo]
        q = z[z.KQ_complete]
        for j, est in enumerate(EST):
            ax = axes[i,j]
            ax.set_title(repo.split("/")[-1].removesuffix("-intermediate-checkpoints"), loc="left", fontsize=10.7, weight="bold", color="#18394d")
            ax.set_title(f"{len(q)} / {len(z)}" if len(z) else "Unresolved", loc="right", fontsize=10)
            if q.empty:
                ax.text(.5,.5,"No complete K + Q scores", transform=ax.transAxes, ha="center")
                ax.set_xticks([])
                ax.set_yticks([])
                continue
            x = q["KQ_"+est+"_erank"]
            y = q.ppl
            if y.max() / y.min() > 4:
                ax.set_yscale("log")
                ticks = [t * 10**k for k in range(0, 16) for t in (1,2,5)
                         if y.min()*.95 < t * 10**k < y.max()*1.05]
                ax.set_yticks(ticks[::max(1,math.ceil(len(ticks)/5))])
                ax.yaxis.set_minor_formatter(NullFormatter())
            else:
                ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_: f"{x:,.3g}"))
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.grid(axis="y", color="#dbe4eb", lw=.8)
            ax.spines[["top","right","left"]].set_visible(False)
            ax.spines["bottom"].set_color("#b8cbd6")
            ax.tick_params(length=0, pad=5, labelsize=9)
            ax.plot(x,y, color=COLORS[j], lw=1, alpha=.55)
            ax.scatter(x,y, s=27, c=COLORS[j], zorder=3)
            for k, mk in [(0,"s"),(-1,"D")]:
                ax.scatter(x.iloc[k],y.iloc[k], marker=mk, edgecolors=COLORS[j],
                           facecolors="white" if k==0 else COLORS[j],s=55,zorder=4)
            ax.margins(.10,.12)
            if not j:
                ax.set_ylabel("Test PPL (log)" if ax.get_yscale()=="log" else "Test PPL", fontsize=10)
    fig.text(.54,.17/height,"Gram effective-rank-weighted mean α", ha="center", fontsize=12)
    fig.savefig(dest,dpi=170)
    plt.close(fig)


def run(out):
    out = Path(out)
    plan = json.loads((out/"plan.json").read_text())
    ep = out/"plan_errors.json"
    errors = json.loads(ep.read_text()) if ep.exists() else {}
    repos = list(dict.fromkeys([p["repo"] for p in plan]+list(errors)))
    frame, other = audit(out, plan)
    stats = summarize(frame, repos)
    # Additional own-estimator results preserve coverage when only the other fit fails.
    own = frame.copy()
    for scope in GROUP:
        for est in EST:
            for method in METHOD:
                col = f"{scope}_{est}_own_{method}"
                if col not in own:
                    own[col] = np.nan
                own[f"{scope}_{est}_{method}"] = own[col]
    aux = []
    for est in EST:
        for scope in GROUP:
            own[scope+"_complete"] = own.issue.eq("") & own[f"{scope}_{est}_erank"].notna()
        part = summarize(own,repos)
        aux.append(part[part.estimator==est])
    pd.concat(aux).to_csv(out/"correlations_by_estimator.csv", index=False)
    if not frame.empty:
        small = frame[frame.repo.str.contains("135M")].copy()
        big = frame[frame.repo.str.contains("360M")].copy()
        paired = small.merge(big,on="tokens",suffixes=("_135M","_360M"),validate="one_to_one")
        paired["same_targets"] = paired.labels_sha_135M.ne("") & paired.labels_sha_135M.eq(paired.labels_sha_360M) & paired.target_sha_135M.eq(paired.target_sha_360M)
        paired.to_csv(out/"matched_tokens.csv",index=False)
    frame.to_csv(out/"means.csv",index=False)
    stats.to_csv(out/"correlations.csv",index=False)
    plot(frame,repos,out/"overview.png")
    lines = ["# Direct α versus sampled test perplexity", "",
             f"{len(frame)} planned checkpoints. {int(frame.ppl.notna().sum())} verified test scores. "
             f"{int(frame.KQ_complete.sum())} complete K + Q and {int(frame.all_complete.sum())} complete block measurements.", "",
             "Spearman ρ uses direct Gram effective-rank-weighted mean α within each run. "
             "Only complete paired fits for the indicated group enter each statistic. "
             "A dash means fewer than five complete checkpoints or no rank variation.", "",
             "| Run | Planned | Test | K + Q | All | K + Q MLE ρ | K + Q Slope-MP ρ | All MLE ρ | All Slope-MP ρ |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for repo in repos:
        z = frame[frame.repo==repo]
        v = stats[(stats.repo==repo)&stats.scope.isin(["KQ","all"])&(stats.method=="erank")]
        nums = [len(z), z.ppl.notna().sum(), z.KQ_complete.sum(), z.all_complete.sum()]
        lines.append("| "+" | ".join([repo]+list(map(str,nums))+[f"{n:+.3f}" if np.isfinite(n)
                     else "—" for n in v.spearman_rho])+" |")
    lines += ["", "## Context check", "",
              "Both predictions score the same final 64 targets per window. Positive gain in nats per target means the extra 128 tokens improved predictions.", ""]
    for repo in repos:
        z = frame[frame.repo==repo].dropna(subset=["gain_nats"])
        if not z.empty:
            last = z.iloc[-1]
            lines.append(f"- {repo} gained from longer context at {(z.gain_nats>0).sum()}/{len(z)} checkpoints. "
                         f"Last verified step {last.step} had gain {last.gain_nats:+.5f} nats per target.")
    lines += ["", "[Checkpoint means and coverage](means.csv) · [All correlations](correlations.csv) · [Pinned plan](plan.json)", "",
              "Each test uses 64 × 256 targets. Scores depend on tokenizer. Earliest positive checkpoint excluded for each size. "
              "Partial means are retained for inspection only.", "", "![K and Q](overview.png)", "", "## Exceptions", ""]
    issues = [f"{repo} resolution failed. {str(msg)[:280]}" for repo,msg in errors.items()] + other
    for row in frame.itertuples():
        if row.issue:
            issues.append(f"{row.repo} step {row.step} — {row.issue}")
        elif not row.all_complete:
            issues.append(f"{row.repo} step {row.step} — {row.KQ_valid:g}/{row.KQ_total:g} K + Q and "
                          f"{row.all_valid:g}/{row.all_total:g} block pairs valid")
    lines += ["- "+" ".join(s.split()).replace("<","&lt;") for s in issues] or ["None."]
    (out/"STATUS.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    run(sys.argv[1])
