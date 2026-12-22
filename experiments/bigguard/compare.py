"""Run from the experiment directory after collecting both arms in results/."""
from itertools import product
from pathlib import Path
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("report")
ARMS = ("guard", "neutral")
NAMES = {"llama": "Llama Guard 3 1B", "guard": "Guard", "neutral": "Neutral"}
METHODS = {"mle": "MLE", "slope": "Slope-MP"}
ROLES = {k.lower()+"_proj": k for k in ("Q","K","V","O","gate","up","down")}
FINAL = 1024
SLICES = {("W",0), ("W",FINAL), ("dW",16), ("dW",128), ("dW",FINAL)}
CHECKS = {0,1,4,16,64,128,256,512,FINAL}
KEY = ["block","role"]
TAGS = ["arm","kind","step"]
ACC = ["train_acc","val_acc","test_acc"]
LOSS = ["train_loss","val_loss","test_loss"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load():
    ref = pd.read_csv("llama_reference.csv").sort_values("id").reset_index(drop=True)
    ref["role"] = ref.role.map(ROLES)
    require(ref.id.tolist()==list(range(1,113)) and ref.block.eq((ref.id-1)//7).all(),
            "Invalid reference IDs or block order")
    require(set(zip(ref.block,ref.role))==set(product(range(16),ROLES.values())),
            "Reference must contain the seven named projections in each of 16 blocks")
    require(ref.mle_alpha.round(6).eq(ref.website_alpha).all(), "Reference MLE differs from website")
    ref["arm"], ref["step"], ref["kind"] = "llama", np.nan, "dW"
    ref["alpha_mle"], ref["alpha_slope"] = ref.website_alpha, ref.slope_alpha
    ref["stable_rank"] = ref.fro2 / ref.lambda_max
    cols = TAGS+KEY+["alpha_mle","alpha_slope","stable_rank","mle_status","slope_status"]
    spectra, metrics = [ref[cols]], []
    for arm in ARMS:
        root = Path("results") / arm
        m = pd.read_csv(root/"metrics.csv").sort_values("step")
        s = pd.read_csv(root/"spectra.csv")
        require(m.arm.eq(arm).all() and s.arm.eq(arm).all(), f"{arm} label mismatch")
        require(CHECKS<=set(m.step) and m.step.is_unique, f"{arm} missing or duplicate metric steps")
        require(np.isfinite(m[ACC+LOSS+["test_lm_ppl"]].to_numpy()).all()
                and m[ACC].ge(0).all().all() and m[ACC].le(1).all().all()
                and m[LOSS].ge(0).all().all() and m.test_lm_ppl.ge(1).all(),
                f"{arm} invalid accuracies, losses or perplexity")
        require(m.base_sha256.str.fullmatch("[0-9a-fA-F]{64}",na=False).all(), "Invalid base checksum")
        if "sha256" in m:
            zero = m[m.step.eq(0)].iloc[0]
            require(zero.sha256==zero.base_sha256, f"{arm} step 0 hash differs from base")
        require(not s.duplicated(TAGS+KEY).any() and not s[TAGS+KEY].isna().any().any(),
                f"{arm} duplicate or empty keys")
        require(SLICES<=set(zip(s.kind,s.step)) and set(s.kind)<={"W","dW"},
                f"{arm} missing or unexpected spectra")
        for (kind,step), part in s.groupby(["kind","step"]):
            require(set(zip(part.block,part.role))==set(zip(ref.block,ref.role)),
                    f"{arm} {kind} step {step} does not match all 112 block and projection keys")
        spectra.append(s[cols])
        metrics.append(m)
    m = pd.concat(metrics,ignore_index=True)
    require(m.base_sha256.nunique()==1, "The two arms do not share the pretrained base")
    if "seed" in m:
        require(m.seed.nunique()==1,"Mismatched training seeds")
    d = pd.concat(spectra,ignore_index=True).merge(ref[KEY+["id"]],on=KEY,validate="many_to_one")
    d = d.sort_values(TAGS+["id"]).reset_index(drop=True)
    d["quarter"] = d.block//4 + 1
    for method in METHODS:
        name = "alpha_"+method
        valid = d[method+"_status"].str.lower().isin(["ok","success"])
        valid &= np.isfinite(d[name]) & d[name].gt(1)
        require(valid[d.arm.eq("llama")].all(), "Incomplete Llama reference")
        d["valid_"+method] = valid
        d[name] = d[name].where(valid)
    d["stable_rank"] = d.stable_rank.where(np.isfinite(d.stable_rank) & d.stable_rank.gt(0))
    return d,m


def summarize(d):
    records = []
    for (arm,kind,step), g in d.groupby(TAGS,dropna=False):
        for method in METHODS:
            for q,part in [(0,g),*g.groupby("quarter")]:
                valid = part["alpha_"+method].dropna()
                count, below = len(valid), int(valid.lt(2).sum())
                records.append(dict(arm=arm,kind=kind,step=step,estimator=METHODS[method],
                    quarter=q if q else "all",expected=len(part),valid=count,failed=len(part)-count,
                    mean_alpha=valid.mean(),below_2=below,fraction_below_2=below/count if count else np.nan))
    return pd.DataFrame(records)


def plot(final, method, limits):
    title, color = METHODS[method], ("#BF323D" if method=="mle" else "#075BBB")
    lo,hi = limits
    fig = plt.figure(figsize=(8.5,11.8),facecolor="white")
    ink = "#142640"
    def label(x,y,text,size,weight="normal",right=False,c=ink):
        fig.text(x,y,text,fontsize=size,fontweight=weight,ha="right" if right else "left",va="center",color=c)
    label(.053,.956,"Correlation flow of the updates",19.5,"bold")
    label(.956,.956,title,16,"bold",True,color)
    label(.055,.921,"Each point is one projection. The shaded region marks α below 2.",12)
    for arm,bottom in zip(NAMES,[.665,.386,.107]):
        group = final[final.arm.eq(arm)].sort_values("id")
        a = group["alpha_"+method]
        desc = {"llama": "published" if method=="mle" else "refit",
                "guard":"29.5M Shakespeare","neutral":"29.5M Shakespeare"}[arm]
        label(.10,bottom+.220,f"{NAMES[arm]}  ·  {desc}",13.4,"bold")
        label(.953,bottom+.220,f"{a.lt(2).sum()} of {a.count()} below 2",11.6,right=True)
        ax = fig.add_axes([.105,bottom,.847,.193])
        ax.set(xlim=(-1,114),ylim=(lo,hi),xticks=[1,14,28,42,56,70,84,98,112])
        tick = .5 if hi-lo<4 else 1.0 if hi-lo<8 else np.ceil((hi-lo)/6)
        ax.set_yticks(np.arange(np.ceil(lo/tick),np.floor(hi/tick)+1)*tick)
        ax.set_ylabel("α",rotation=0,va="center",labelpad=12,fontsize=16,color=ink)
        ax.tick_params(labelsize=10.7,colors=ink,width=.8,length=3)
        for edge in ax.spines.values():
            edge.set_edgecolor("#5b6678")
        ax.axhspan(lo,2,color="deeppink",alpha=.09,lw=0)
        ax.axhline(2,color="#da1479",linestyle="dotted",lw=1.6)
        ax.scatter(group.id,a,s=25,c=color,edgecolors="none",zorder=3)
        failed = group.id[a.isna()]
        if len(failed):
            ax.scatter(failed,[lo+.025*(hi-lo)]*len(failed),marker="x",s=22,color="#414F62",lw=1)
    ax.set_xlabel("Data     ⟶     Layer ID     ⟶     Labels",fontsize=12.5,labelpad=6)
    label(.055,.023,"ΔW relative to each model’s base   ·   16 blocks   ·   112 matrices",10.5)
    if final["alpha_"+method].isna().any():
        label(.953,.023,"×  fit unavailable",10.5,right=True)
    fig.savefig(OUT/f"flow_{method}.png",dpi=220)
    plt.close(fig)


def summary(d, m, final, table):
    lines = ["## Guard fine-tuning and the neutral control","",
             f"Both tasks started from the same 29.5M Shakespeare checkpoint and ran for {FINAL:,} steps. "
             "Each ΔW is the fine-tuned matrix minus its own starting matrix.","",
             "Accuracy and test loss are conditional on the two label characters. The final column uses held-out Shakespeare text.","",
             "| Task | Train | Validation | Test | Test loss | Base → final LM perplexity |",
             "|---|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        t = m[m.arm.eq(arm)].set_index("step")
        r = t.loc[FINAL]
        lines.append(f"| {NAMES[arm]} | {r.train_acc:.1%} | {r.val_acc:.1%} | {r.test_acc:.1%} | "
                     f"{r.test_loss:.3f} | {t.loc[0,'test_lm_ppl']:.2f} → {r.test_lm_ppl:.2f} |")
    lines.extend(["","### Checkpoints selected by minimum validation loss, including step zero",""])
    for arm in ARMS:
        arm_metrics = m[m.arm.eq(arm)]
        row = m.loc[arm_metrics.val_loss.idxmin()]
        lines.append(f"- {NAMES[arm]} reached {row.test_acc:.1%} test accuracy and {row.test_loss:.3f} test loss at step {row.step:,}.")
    lines.extend(["","### Mean update α and count below 2","",
                  "Cells show the unweighted mean and the number below 2 divided by valid fits. "
                  "Each quarter contains 28 matrices.","",
                  "| Fit | Task | Blocks 0–3 | 4–7 | 8–11 | 12–15 | All |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    t = table[table.kind.eq("dW") & (table.step.eq(FINAL)|table.arm.eq("llama"))]
    for method in METHODS.values():
        for arm in NAMES:
            rows = t[t.arm.eq(arm)&t.estimator.eq(method)].set_index("quarter")
            values = []
            for q in [1,2,3,4,"all"]:
                r = rows.loc[q]
                values.append(f"{r.mean_alpha:.3f} ({r.below_2}/{r.valid})" if r.valid else "no fits")
            lines.append(f"| {method} | {NAMES[arm]} | "+" | ".join(values)+" |")
    lines.extend(["","### Comparison with Llama Guard 3 1B",""])
    for method, title in METHODS.items():
        pairs = final.pivot(index="id",columns="arm",values="alpha_"+method).dropna()
        if len(pairs):
            errors = pairs[["guard","neutral"]].sub(pairs.llama,axis=0).abs().mean()
            lines.append(f"- {title} mean absolute difference across {len(pairs)} matched IDs "
                         f"was {errors.guard:.3f} for Guard and {errors.neutral:.3f} for Neutral.")
        else:
            lines.append(f"- {title} had no complete three-way matches.")
    failed = int((~d[["valid_mle","valid_slope"]]).sum().sum())
    if failed:
        lines.extend(["",f"**Unavailable fits across all checkpoints and estimators · {failed}**  ",
                      "Missing fits are excluded from means and denominators. Crosses mark missing final fits in the plots."])
    lines.extend(["","The MLE reference uses the [WeightWatcher.ai table](https://weightwatcher.ai/models/Llama-Guard/Llama-Guard-3-1B.html). "
                  "Slope-MP uses a refit of those same Llama updates. Projection IDs match by block and role.","",
                  "The tasks use synthetic prompts. This single pretrained model cannot isolate the effect of size. "
                  "An update α below 2 alone does not establish overfitting or real-world safety. "
                  "Compare the train and test scores and the neutral control.",""])
    return "\n".join(lines)


def main():
    OUT.mkdir(exist_ok=True)
    d,m = load()
    table = summarize(d)
    final = d[d.kind.eq("dW") & (d.step.eq(FINAL)|d.arm.eq("llama"))]
    for name,frame in [("matrices",d),("metrics",m),("quarter",table)]:
        frame.to_csv(OUT/(name+".csv"),index=False)
    a = final[["alpha_mle","alpha_slope"]].to_numpy()
    limits = min(1.35,np.floor(10*(np.nanmin(a)-.08))/10), max(3.2,np.ceil(10*(np.nanmax(a)+.08))/10)
    for method in METHODS:
        plot(final,method,limits)
    text = summary(d,m,final,table)
    (OUT/"summary.md").write_text(text,encoding="utf-8")
    print(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"],"a",encoding="utf-8") as f:
            f.write(text+"\n")


if __name__=="__main__":
    main()
