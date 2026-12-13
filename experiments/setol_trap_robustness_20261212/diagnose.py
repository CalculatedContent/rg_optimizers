import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import weightwatcher as ww
from weightwatcher import trap_robustness as tr

out=Path("diagnostics")
out.mkdir(exist_ok=True)
rows=[]
for f in sorted(Path("runs").rglob("best_weights.npz")):
    config=json.loads((f.parent/"config.json").read_text())
    seed,lr=config["seed"],config["lr"]
    if lr != .32: continue
    w=np.load(f)["w0"].T.copy()
    layer=nn.Linear(w.shape[1],w.shape[0],bias=False)
    with torch.no_grad(): layer.weight.copy_(torch.from_numpy(w))
    watcher=ww.WeightWatcher(model=nn.Sequential(layer))
    runs=[]
    original=tr._detect
    def capture(*args,**kwargs):
        r=original(*args,**kwargs)
        runs.append(r)
        return r
    tr._detect=capture
    try:
        summary=watcher.analyze_trap_robustness(seed=config["robustness_seed"],svd_method="accurate")
    finally:
        tr._detect=original
    a,b=runs
    matrix,left,right=tr._overlaps(a,b)
    assert matrix.shape==(1,1),summary
    T=[r.entries(0,w.size)[0].reshape(w.shape) for r in runs]
    svd=[np.linalg.svd(t,full_matrices=False) for t in T]
    leading=[s[0]*np.outer(u[:,0],v[0]) for u,s,v in svd]
    residual=[t-l for t,l in zip(T,leading)]
    dot=lambda x,y:float(np.vdot(x,y))
    raw=dot(*T)
    np.testing.assert_allclose(abs(raw),matrix[0,0],atol=1e-10)
    terms=[dot(*leading),dot(leading[0],residual[1]),dot(residual[0],leading[1]),dot(*residual)]
    np.testing.assert_allclose(sum(terms),raw,atol=1e-10)
    row=dict(seed=seed,lr=lr,matrix_cosine=float(matrix[0,0]),left_cosine=float(left[0,0]),right_cosine=float(right[0,0]),leading_rank1_cosine=float(left[0,0]*right[0,0]),rank1_energy=[float(s[0]**2) for u,s,v in svd],signed_frobenius=raw,decomposition=terms,mean_weights=float(w.mean()),mean_traps=[float(t.mean()) for t in T])
    rows.append(row)
    print("DIAGNOSTIC",json.dumps(row),flush=True)
    np.savez_compressed(out/f"seed{seed}.npz",W=w,T1=T[0],T2=T[1],L1=leading[0],L2=leading[1],R1=residual[0],R2=residual[1],inverse1=a.inverse,inverse2=b.inverse)
assert len(rows)==5,rows
(out/"results.json").write_text(json.dumps(rows,indent=2))
