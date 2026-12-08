"""Post-hoc matched-seed spectral refit. No training or weight modification."""
import contextlib
import importlib.metadata
import io
import json
import math
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import weightwatcher as ww

ROOT = Path(__file__).resolve().parent
EXPS = ROOT.parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
assert importlib.metadata.version("weightwatcher") == "0.7.7"
torch.set_num_threads(1)
summary = []
layers = []

def fit(weight, clipped):
    m = torch.nn.Sequential(torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False))
    with torch.no_grad():
        m[0].weight.copy_(weight)
    kw = {"fix_fingers": "clip_xmax"} if clipped else {}
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        result = json.loads(ww.WeightWatcher(m).analyze(**kw).to_json(orient="records"))
    assert len(result) == 1, result
    row = result[0]
    if clipped:
        assert "num_fingers" in row and "raw_alpha" in row, row
    return row

def valid(f):
    return f.get("status") == "success" and all(
        isinstance(f.get(k), (int, float)) and math.isfinite(f[k])
        for k in ("alpha", "M", "num_pl_spikes", "D")
    ) and f["M"] > 0 and f["num_pl_spikes"] > 0 and f["D"] >= 0

def average(fits):
    good = [f for f in fits if valid(f)]
    w = [(f["num_pl_spikes"]/f["M"])/(f["D"]+.02) for f in good]
    return sum(f["alpha"]*a for f,a in zip(good,w))/sum(w) if w else None

def analyze(label, step, state, record):
    assert torch.equal(state["transformer.wte.weight"], state["lm_head.weight"])
    raw, clipped, raw_blocks, clipped_blocks = [], [], [], []
    def add(name, w, family, count):
        a,b = fit(w, False),fit(w, True)
        if count:
            raw.append(a)
            clipped.append(b)
            if ".h." in name:
                raw_blocks.append(a); clipped_blocks.append(b)
        for method,f in (("raw",a),("clip_xmax",b)):
            layers.append(dict(optimizer=label, seed=1340, step=step, matrix=name,
                               projection=family, included_in_average=count, method=method, **f))
    for name,w in state.items():
        if w.ndim != 2 or name == "lm_head.weight":
            continue
        w = w.detach().cpu()
        add(name,w,"packed" if name.endswith(".attn.c_attn.weight") else "matrix",True)
        if name.endswith(".attn.c_attn.weight"):
            assert w.shape[0] == 3*w.shape[1]
            for tag,p in zip(("Q","K","V"),w.chunk(3,dim=0)):
                add(name,p,tag,False)
    assert len(raw)==len(clipped)==18
    assert len(raw_blocks)==len(clipped_blocks)==16
    summary.append(dict(optimizer=label,seed=1340,step=step,
        validation_ppl=record["validation"]["perplexity"],
        train_ppl=record.get("train",{}).get("perplexity"),
        test_ppl=record.get("test",{}).get("perplexity"),
        alpha_raw=average(raw),alpha_clip_xmax=average(clipped),
        blocks_raw=average(raw_blocks),blocks_clip_xmax=average(clipped_blocks),
        raw_valid=sum(valid(f) for f in raw),clipped_valid=sum(valid(f) for f in clipped),
        matrices_with_fingers=sum(f.get("num_fingers",0)>0 for f in clipped)))
    print(json.dumps(summary[-1]), flush=True)

for label,arm in (("SGDM","sgdm"),("AdamW","adamw")):
    folder=EXPS/f"2026-11-24_{arm}_replay"/"runs"/"seed_1340"
    d=json.loads((folder/arm/"seed_1340"/"result.json").read_text())
    assert d["seed"]==1340 and d["completed"]
    records={r["step"]:dict(r) for r in d["history"]}
    records[20000].update(d["endpoint"]["metrics"])
    with zipfile.ZipFile(folder/"checkpoints.zip") as z:
        for step in (2000,20000):
            with z.open(f"checkpoint_{step}.pt") as f:
                record=torch.load(io.BytesIO(f.read()),map_location="cpu",weights_only=False)
            assert record["progress"]["step"]==step and record["identity"]["seed"]==1340
            analyze(label,step,record["model"],records[step])

for label,folder in (("Muon pilot",ROOT/"inputs"/"pilot"),
                     ("Muon grid LR .005 m .95",ROOT/"inputs"/"grid")):
    results=list(folder.rglob("result.json"))
    assert len(results)==1,results
    d=json.loads(results[0].read_text())
    assert d["seed"]==1340 and d["completed"]
    records={r["step"]:r for r in d["history"]}
    paths=sorted(folder.rglob("step_*.pt"))
    assert len(paths)==41,len(paths)
    for path in paths:
        step=int(path.stem.split("_")[-1])
        state=torch.load(path,map_location="cpu",weights_only=True)
        analyze(label,step,state,records[step])

df=pd.DataFrame(summary)
assert len(df)==86 and len(layers)==86*30*2
df.to_csv(OUT/"matched_clip_xmax_summary.csv",index=False)
pd.DataFrame(layers).to_csv(OUT/"matched_clip_xmax_layers.csv",index=False)
df[df.step.isin([2000,20000])].to_csv(OUT/"matched_clip_xmax_endpoints.csv",index=False)

for col,filename in (("alpha_clip_xmax","validation_vs_clipped_alpha_max6.png"),("alpha_raw","validation_vs_raw_alpha_max6.png")):
    fig,ax=plt.subplots(figsize=(8,5))
    for label,g in df[df.step>0].groupby("optimizer",sort=False):
        ax.plot(g[col].where(g[col]<=6),g.validation_ppl,marker="o",ms=3,label=label)
    ax.set(xlim=(1,6),xlabel="Confidence-weighted k/M average alpha",ylabel="Validation character perplexity",title="Matched seed 1340 | "+("clip_xmax" if col.endswith("clip_xmax") else "ordinary fit"))
    ax.axvline(2,color="gray",linestyle="--",linewidth=1)
    ax.legend(fontsize=8);ax.grid(alpha=.2);fig.tight_layout()
    fig.savefig(OUT/filename,dpi=170);plt.close(fig)
