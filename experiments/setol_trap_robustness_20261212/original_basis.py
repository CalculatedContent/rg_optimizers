"""Original W singular-vector identity across independent trap detections.
Uses the pinned WeightWatcher detector; no changes to WeightWatcher or training."""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
import scipy.linalg as la
import torch
from torch import nn
import weightwatcher as ww
from weightwatcher import trap_robustness as tr

p=argparse.ArgumentParser()
p.add_argument("--seed",type=int,required=True)
p.add_argument("--nperm",type=int,default=8)
a=p.parse_args()
torch.set_num_threads(2)
root=Path("runs")
out=Path("basis_results")
out.mkdir(exist_ok=True)
low=root/f"setol-seed-{a.seed}-lr-0.16"
high=root/f"setol-seed-{a.seed}-lr-0.32"
lc=json.loads((low/"config.json").read_text())
hc=json.loads((high/"config.json").read_text())
assert lc["init_sha256"]==hc["init_sha256"]
def load(d,role):
    return np.load(d/f"{role}_weights.npz")["w0"].T.copy()
W=load(high,"best")
rng=np.random.default_rng(96000+a.seed)
def shuffle(x):
    return rng.permutation(x.ravel()).reshape(x.shape)
C=W.astype(float)-W.mean(dtype=float)
gauss=rng.standard_normal(W.shape)
base=rng.standard_normal(W.shape); base-=base.mean()
pa=base.copy(); pa[7,13]+=160
pb=base.copy(); pb[43,89]+=160
collision=pa.copy(); collision[7,89]+=160
degenerate=pa.copy(); degenerate[43,89]+=160
cases={"init":load(high,"initial"),"lr016":load(low,"best"),"lr032":W,
       "lr032_centered":C,"lr032_shuffle1":shuffle(W),"lr032_shuffle2":shuffle(W),
       "mean_gaussian":gauss*float(W.std())+float(W.mean()),
       "plant_a":pa,"plant_b":pb,"collision":collision,"degenerate":degenerate}

def projection(w):
    w=np.ascontiguousarray(w,dtype=np.float32)
    model=nn.Sequential(nn.Linear(w.shape[1],w.shape[0],bias=False))
    with torch.no_grad(): model[0].weight.copy_(torch.from_numpy(w))
    watcher=ww.WeightWatcher(model=model)
    orig=tr._detect
    captured=[]
    def record(watcher,layer,params,rng):
        matrix=layer.Wmats[0].copy()
        r=orig(watcher,layer,params,rng)
        captured.append((matrix,r))
        return r
    tr._detect=record
    try:
        watcher.analyze_trap_robustness(seed=hc["robustness_seed"],
            n_permutations=a.nperm,svd_method="accurate")
    finally: tr._detect=orig
    assert len(captured)==a.nperm
    M=captured[0][0].astype(float)
    U,s,Vh=la.svd(M,full_matrices=True,check_finite=False)
    k=len(s)
    assert np.allclose(M,(U[:,:k]*s)@Vh[:k],rtol=1e-5,atol=1e-8)
    def describe(q):
        ii=np.argsort(q)[::-1][:5]
        return {"mode":int(ii[0]),"mass":float(q[ii[0]]),
                "top5_modes":ii.tolist(),"top5_masses":q[ii].tolist(),
                "entropy":float(-np.sum(q*np.log(np.maximum(q,1e-300))))}
    def gap(j):
        if j>=k or s[j]==0: return None
        neighbors=[abs(s[j]-s[i])/s[j] for i in (j-1,j+1) if 0<=i<k]
        return float(min(neighbors)) if neighbors else None
    rows=[]; data={"original_s":s}
    for t,(matrix,r) in enumerate(captured,1):
        assert np.array_equal(matrix,captured[0][0])
        for j,flat in enumerate(r.entries(0,M.size) if len(r.left) else [],1):
            T=flat.reshape(M.shape)
            u,v=r.left[j-1],r.right[j-1]
            L=U.T@u; R=Vh@v
            l=L**2; rr=R**2
            np.testing.assert_allclose([l.sum(),rr.sum()],[1,1],atol=1e-9)
            # Also test projection of the full normalized trap on the paired
            # original rank-one SVD modes, rather than its leading factors.
            diag=np.sum(U[:,:k]*(T@Vh[:k].T),axis=0)
            dl,dr,dd=describe(l),describe(rr),describe(diag**2)
            q=np.abs(diag)**2
            paired=l[:k]*rr[:k]
            dp=describe(paired)
            row={"run":t,"trap":j,"left":dl,"right":dr,"paired_full":dd,
                 "paired_factors":dp,"diag_total_mass":float(q.sum()),
                 "left_gap":gap(dl["mode"]),"right_gap":gap(dr["mode"]),
                 "paired_gap":gap(dd["mode"]),"rank1_energy":float(np.linalg.norm(T@v)**2),
                 "left_uniform":float(abs(u.sum())/np.sqrt(len(u))),
                 "right_uniform":float(abs(v.sum())/np.sqrt(len(v)))}
            rows.append(row)
            key=f"r{t}_t{j}"
            data.update({key+"_left_coeff":L,key+"_right_coeff":R,
                         key+"_paired_coeff":diag})
    return rows,data,[len(r.left) for _,r in captured]

allrows={}
for name,w in cases.items():
    rows,data,counts=projection(w)
    edges=[]
    for x,y in itertools.combinations(rows,2):
        if x["run"]==y["run"]: continue
        xx=f'r{x["run"]}_t{x["trap"]}'
        yy=f'r{y["run"]}_t{y["trap"]}'
        e={"a":[x["run"],x["trap"]],"b":[y["run"],y["trap"]]}
        for key in ("left","right","paired_full","paired_factors"):
            e[key+"_same"]=x[key]["mode"]==y[key]["mode"]
        for key in ("left","right","paired"):
            X=data[xx+"_"+key+"_coeff"]; Y=data[yy+"_"+key+"_coeff"]
            n=np.linalg.norm(X)*np.linalg.norm(Y)
            e[key+"_coeff_cos"]=float(abs(X@Y)/n) if n>0 else None
        edges.append(e)
    np.savez_compressed(out/f"{name}_projections.npz",**data)
    allrows[name]={"counts":counts,"modes":rows,"edges":edges}
    (out/"original_basis.json").write_text(json.dumps(allrows,indent=2,allow_nan=False))
    print("BASIS_CASE",json.dumps({"seed":a.seed,"case":name,"counts":counts,
          "candidate_edges":len(edges),
          "same_left":sum(e["left_same"] for e in edges),
          "same_right":sum(e["right_same"] for e in edges),
          "same_both":sum(e["left_same"] and e["right_same"] for e in edges),
          "same_paired_full":sum(e["paired_full_same"] for e in edges),
          "same_paired_factors":sum(e["paired_factors_same"] for e in edges),
          "mode_summary":[{"run":r["run"],"trap":r["trap"],
             "left":[r["left"]["mode"],r["left"]["mass"]],
             "right":[r["right"]["mode"],r["right"]["mass"]],
             "paired":[r["paired_full"]["mode"],r["paired_full"]["mass"]],
             "paired_factor":[r["paired_factors"]["mode"],r["paired_factors"]["mass"]],
             "diag_total":r["diag_total_mass"],
             "left_gap":r["left_gap"],"right_gap":r["right_gap"]} for r in rows]}),flush=True)
