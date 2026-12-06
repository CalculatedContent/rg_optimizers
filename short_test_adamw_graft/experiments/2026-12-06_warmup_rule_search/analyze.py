"""Rank warmups by mean validation PPL; never by test PPL or alpha."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

WARMUPS=(100,200,500,1000,2000)
SEEDS=tuple(range(1340,1345))
ARMS=("adamw","sgdm")

def write_csv(path,rows):
    if not rows: raise ValueError(f"No rows for {path}")
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader();w.writerows(rows)

def analyze(root,end):
    rows=[];selected=[];ranked=[]
    for arm in ARMS:
        for warmup in WARMUPS:
            for seed in SEEDS:
                d=root/"runs"/f"warmup_{warmup:05d}"/arm/f"seed_{seed}"
                hist=json.loads((d/"history.json").read_text())
                design=json.loads((d/"design.json").read_text())
                schedule=design["schedule"]
                if (schedule["warmup_steps"],schedule["max_steps"],schedule["cosine_end"])!=(warmup,100000,100000):
                    raise ValueError(f"Wrong schedule {d}")
                if [r["step"] for r in hist]!=list(range(0,end+1,500)):
                    raise ValueError(f"Incomplete history {d}")
                seed_rows=[]
                for r in hist:
                    if r["cw_kN"]["valid"]!=18: raise ValueError(f"Missing fits {d}")
                    item=dict(arm=arm,warmup=warmup,seed=seed,step=r["step"],
                        alpha=r["cw_kN"]["alpha"],alpha_sqrt=r["cw_sqrt_kN"]["alpha"],
                        val_ppl=r["validation"]["perplexity"],test_ppl=r["test"]["perplexity"],
                        train_ppl=r.get("train",{}).get("perplexity"),
                        learning_rate=r.get("lr"))
                    seed_rows.append(item)
                rows.extend(seed_rows)
                best=min(seed_rows,key=lambda r:(r["val_ppl"],r["step"]))
                selected.append(best)
    groups={}
    for r in rows:
        groups.setdefault((r["arm"],r["warmup"],r["step"]),[]).append(r)
    summary=[]
    for (arm,warmup,step),g in sorted(groups.items()):
        if len(g)!=5 or {r["seed"] for r in g}!=set(SEEDS): raise ValueError("Incomplete seed cohort")
        q=dict(arm=arm,warmup=warmup,step=step,n=5)
        for key in ("alpha","alpha_sqrt","val_ppl","test_ppl","train_ppl"):
            v=[r[key] for r in g if r[key] is not None]
            if not v: continue
            if len(v)!=5: raise ValueError(f"Incomplete metric {key}")
            q[key]=mean(v);q[key+"_ci95_half"]=2.77644511*stdev(v)/math.sqrt(5)
        summary.append(q)
    for arm in ARMS:
        for warmup in WARMUPS:
            g=[r for r in summary if r["arm"]==arm and r["warmup"]==warmup]
            best=min(g,key=lambda r:(r["val_ppl"],r["step"]))
            final=g[-1]
            sel=[r for r in selected if r["arm"]==arm and r["warmup"]==warmup]
            ranked.append(dict(arm=arm,warmup=warmup,through_step=end,
                best_mean_val_ppl=best["val_ppl"],best_mean_step=best["step"],
                corresponding_test_ppl=best["test_ppl"],corresponding_alpha=best["alpha"],
                final_val_ppl=final["val_ppl"],final_test_ppl=final["test_ppl"],
                final_train_ppl=final.get("train_ppl"),final_alpha=final["alpha"],
                mean_per_seed_selected_val_ppl=mean(r["val_ppl"] for r in sel),
                mean_per_seed_selected_test_ppl=mean(r["test_ppl"] for r in sel)))
    ranked.sort(key=lambda r:(r["arm"],r["best_mean_val_ppl"]))
    out=root/"analysis"/f"through_{end}"
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/"per_seed.csv",rows)
    write_csv(out/"mean_trajectory.csv",summary)
    write_csv(out/"validation_selected_per_seed.csv",selected)
    write_csv(out/"warmup_ranking.csv",ranked)
    (out/"status.json").write_text(json.dumps(dict(through_step=end,complete_cohorts=10,checkpoints=len(rows),
        ranking="Minimum of five-seed mean validation PPL curve, ties earliest step",test="Descriptive; not used to choose warmup",ranked=ranked),indent=2)+"\n")
    for r in ranked: print(json.dumps(r),flush=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for arm in ARMS:
        for split in ("val","test","train"):
            for xkey in ("alpha","step"):
                fig,ax=plt.subplots(figsize=(7,5))
                for warmup in WARMUPS:
                    g=[r for r in summary if r["arm"]==arm and r["warmup"]==warmup and r["step"]>0 and r.get(split+"_ppl") is not None]
                    ax.plot([r[xkey] for r in g],[r[split+"_ppl"] for r in g],marker=".",markersize=3,label=f"{warmup:,} updates")
                if xkey=="alpha": ax.axvline(2,linestyle="--",color="gray",linewidth=1)
                ax.set_xlabel("Confidence-weighted k/N alpha" if xkey=="alpha" else "Optimizer updates")
                ax.set_ylabel(f"{split.title()} perplexity")
                ax.set_yscale("log")
                ax.set_title(f"{arm.upper()} warmup search through {end:,}")
                ax.legend(title="Warmup");ax.grid(alpha=.2)
                fig.tight_layout();fig.savefig(out/f"{arm}_{split}_ppl_vs_{xkey}.png",dpi=150);plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path);p.add_argument("end",type=int)
    a=p.parse_args();analyze(a.root,a.end)
