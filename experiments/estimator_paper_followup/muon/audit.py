"""Reconstruct historical Muon fits, then optionally refit every saved weight."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ARMS = ("control", "hold005", "hold010", "hold020", "momentum99")
TYPES = ("K", "Q", "V", "O", "MLP_in", "MLP_out")
ROLES = {"attn.c_attn": "QKV", "attn.c_proj": "O",
         "mlp.c_fc": "MLP_in", "mlp.c_proj": "MLP_out",
         "wte": "token", "wpe": "position"}
REFITS = ("MLE_KS10", "Slope_MP", "Silverstein")
RUN = 48003391297


def role(name):
    m = re.fullmatch(r"transformer\.(?:h\.(\d+)\.)?(.+)\.weight", name)
    return int(m[1]) if m[1] else -1, ROLES[m[2]]


def record(step, ppl, name, kind, method, fit):
    depth, default = role(name)
    return dict(step=step, validation_ppl=ppl, layer=name, depth=depth,
                kind=kind or default, method=method, alpha=fit.get("alpha"),
                k=fit.get("k", fit.get("num_pl_spikes")), M=fit.get("M"),
                D=fit.get("D"), status=fit.get("status", "missing"),
                warning=fit.get("warning"), fingers=fit.get("num_fingers"),
                at_bound=bool(fit.get("alpha_at_bound", False)),
                error=fit.get("error"))


def read(path):
    return json.loads(path.read_text())


def historical(rows):
    for r in rows:
        t, p = r["step"], r["validation"]["perplexity"]
        assert len(r["qkv_separate"]) == 12
        for method, key in [("raw", "alpha"), ("clip_xmax", "alpha_clip_xmax")]:
            mats = r[key]["matrices"]
            assert len(mats) == 18
            for m in mats + r["qkv_separate"]:
                fits = m[method] if "projection" in m else m["fits"]
                yield record(t, p, m["matrix"], m.get("projection"), method,
                             fits[0] if len(fits) == 1 else {})


def refit(root, ppls, out):
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "estimator_paper_cpu"))
    from run import evaluate, write
    files = sorted((root / "weights").glob("step_*.pt"))
    assert len(files) > 1
    for f in files:
        t = int(f.stem.split("_")[-1])
        sha = hashlib.sha256(f.read_bytes()).hexdigest()
        state = torch.load(f, map_location="cpu", weights_only=True)
        print(t, f.name, sha, flush=True)
        for name, a in state.items():
            if a.ndim != 2 or name == "lm_head.weight":
                continue
            _, kind = role(name)
            parts = list(zip("QKV", a.chunk(3, dim=0))) if kind == "QKV" else []
            for k, w in [(kind, a)] + parts:
                x = np.linalg.svd(w.double().numpy(), compute_uv=False) ** 2
                for method in REFITS:
                    meta = dict(step=t, layer=name, kind=k, sha256=sha, M=len(x))
                    frow = evaluate(x, tuple(w.shape), method, meta)
                    write(out / "diagnostics.jsonl", frow)
                    # Use the same conditional discrepancy across refits. Native
                    # full-CDF KS for population fits is a different statistic.
                    frow["D"] = frow.get("shared_conditional_tail_ks")
                    yield record(t, ppls[t], name, k, method, frow)


def summarize(frame):
    groups = ["method", "kind", "step", "validation_ppl"]
    packed = frame[~frame.kind.isin(["K", "Q", "V"])]
    blocks = packed[packed.depth >= 0]
    d = pd.concat([frame, packed.assign(kind="packed_all"), blocks.assign(kind="packed_blocks")])
    d = d.assign(weighted=d.alpha*d.confidence, weighted_tail=d.alpha*d["tail"],
                 strict=d.confidence * ~d.flagged)
    d["weighted_strict"] = d.alpha * d.strict
    sums = d.groupby(groups, sort=True).agg(
        n=("valid", "sum"), total=("valid", "size"), n_flagged=("flagged", "sum"),
        w=("confidence", "sum"), w_tail=("tail", "sum"), w_strict=("strict", "sum"),
        wx=("weighted", "sum"), wtx=("weighted_tail", "sum"),
        wsx=("weighted_strict", "sum")).reset_index()
    sums["alpha_confidence"] = sums.wx / sums.w
    sums["alpha_k_over_M"] = sums.wtx / sums.w_tail
    sums["alpha_sensitivity"] = sums.wsx / sums.w_strict
    return sums.drop(columns=["wx", "wtx", "wsx"])


def plot(sums, arm, out, best):
    methods = sums.method.unique()
    for method in methods:
        df = sums[sums.method == method]
        fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, layout="constrained")
        for i, keys in enumerate([TYPES[:3], TYPES[3:]]):
            ax = axes[i]
            for j, key in enumerate(keys):
                d = df[df.kind == key]
                x = d.step / 1000
                color = ("#0072B2", "#D55E00", "#008660")[j]
                ax.plot(x, d.alpha_confidence, c=color, lw=1.2, label=key)
                ax.plot(x, d.alpha_k_over_M, c=color, lw=0.85, ls="--", alpha=.65)
                marked = d.n_flagged > 0
                ax.scatter(x[marked], d.alpha_confidence[marked], s=6, color=color)
            ax.axhline(2, ls=":", c=".35")
            ax.set_ylabel("α")
            ax.legend(ncol=3, fontsize=9)
        d = df[df.kind == "K"]
        axes[2].plot(d.step/1000, d.validation_ppl, color="#464459")
        axes[2].set_ylabel("Validation perplexity")
        axes[2].set_xlabel("Training step (thousands)")
        for ax in axes:
            ax.axvline(best/1000, color="gray", ls=":")
            ax.grid(True, alpha=.17)
        fig.suptitle(f"Tiny Shakespeare  •  Muon {arm}  •  {method}  •  seed 1340\n"
                     "Solid = confidence weighted    Dashed = tail weighted    "
                     "Dots = flagged fit(s)    Vertical = best validation", fontsize=11)
        fig.savefig(out/f"{arm}_{method}.png", dpi=175)
        plt.close(fig)


def main(root, arm, out, refits):
    out.mkdir(parents=True, exist_ok=True)
    design, status = read(root/"design.json"), read(root/"status.json")
    assert design["config"] == status["config"] == arm and design["seed"] == 1340
    paths = sorted((root/"observations").glob("step_*.json"))
    rows = [read(f) for f in paths]
    ppls = {r["step"]:r["validation"]["perplexity"] for r in rows}
    assert len(ppls) == len(rows) and max(ppls) == status["last_observation_step"]
    assert min(ppls, key=ppls.get) == status["best_step"]
    data = list(refit(root, ppls, out) if refits else historical(rows))
    d = pd.DataFrame(data)
    assert not d.duplicated(["step","method","kind","depth"]).any()
    d["valid"] = (d.status.isin(["ok", "success"]) & np.isfinite(d.alpha) &
                  np.isfinite(d.D) & (d.D >= 0) & (d.M > 0) & (d.k > 0) & (d.k <= d.M))
    d["tail"] = (d.k/d.M).where(d.valid, 0.)
    d["confidence"] = (d["tail"]/(d.D+.02)).where(d.valid, 0.)
    d["short_tail"] = d.k < 10
    d["flagged"] = ~d.valid | d.short_tail | d.at_bound | (d.alpha <= 1)
    d["arm"] = arm
    d.to_csv(out/"layers.csv", index=False)
    sums = summarize(d)
    sums["arm"] = arm
    sums.to_csv(out/"trajectories.csv", index=False)
    receipt = dict(source_run=RUN, config=arm, seed=1340, first_step=min(ppls),
                   last_observation=max(ppls), last_update=status["step"],
                   source_step=status["source_step"], best_step=status["best_step"],
                   best_ppl=min(ppls.values()), last_ppl=ppls[max(ppls)],
                   steps_analyzed=int(d.step.nunique()), observations=len(rows),
                   fits=len(d), flagged=int(d.flagged.sum()), valid=int(d.valid.sum()))
    if not refits:
        look = sums.set_index(["step","kind","method"])
        errors = []
        for r in rows:
            for kind, prefix in [("packed_all",""),("packed_blocks","blocks_")]:
                for m in ("raw","clip_xmax"):
                    for key in ("alpha_confidence","alpha_k_over_M"):
                        actual = look.loc[(r["step"],kind,m),key]
                        saved = r["weighted_"+m][prefix+key]
                        errors.append(abs(actual-saved))
        receipt.update(reconciled=len(errors), max_abs_error=max(errors))
        assert np.isfinite(errors).all() and max(errors)<1e-8, receipt
    print(json.dumps(receipt),flush=True)
    (out/"summary.json").write_text(json.dumps(receipt, indent=2))
    plot(sums, arm, out, status["best_step"])
    assert set(d[d.valid].method) == (set(REFITS) if refits else {"raw","clip_xmax"})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("arm",choices=ARMS)
    p.add_argument("out",type=Path)
    p.add_argument("--refits",action="store_true")
    args = p.parse_args()
    main(args.root, args.arm, args.out, args.refits)
