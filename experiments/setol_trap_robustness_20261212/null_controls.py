"""Independent, saved-checkpoint validation of candidate trap matching metrics.

Instrument the actual PR #405 detector, without changing it. Preserve all
candidate edges, including rejected edges, and compare against exact-marginal
nulls, centered weights, and planted controls. No training.
"""
import argparse
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.linalg as la
import torch
from torch import nn
import weightwatcher as ww
from weightwatcher import trap_robustness as tr


def cosine(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(abs(np.vdot(a, b)) / (na * nb)) if na > 1e-12 and nb > 1e-12 else np.nan


def detect(w, seed, nperm):
    w = np.ascontiguousarray(w, dtype=np.float32)
    model = nn.Sequential(nn.Linear(w.shape[1], w.shape[0], bias=False))
    with torch.no_grad():
        model[0].weight.copy_(torch.from_numpy(w))
    watcher = ww.WeightWatcher(model=model)
    captured = []
    original = tr._detect
    def record(watcher, layer, params, rng):
        matrix = layer.Wmats[0].copy()
        r = original(watcher, layer, params, rng)
        captured.append((matrix, r))
        return r
    tr._detect = record
    try:
        summary = watcher.analyze_trap_robustness(
            seed=seed, n_permutations=nperm, svd_method="accurate",
            overlap_threshold=.9)
    finally:
        tr._detect = original
    assert len(captured) == nperm, len(captured)
    assert len(summary) == nperm*(nperm-1)//2
    runs = []
    for matrix, r in captured:
        assert matrix.shape in (w.shape, w.T.shape)
        # Validate the actual analyzed matrix is the given matrix, up to a
        # possible transpose and the framework's global normalization.
        oriented = w if matrix.shape == w.shape else w.T
        assert cosine(matrix, oriented) > 1-1e-6
        shape = matrix.shape
        modes = []
        if len(r.left):
            assert shape == (r.perm_left.shape[1],r.perm_right.shape[1])
            for k, flat in enumerate(r.entries(0,matrix.size)):
                T = flat.reshape(shape)
                np.testing.assert_allclose(np.linalg.norm(T),1,rtol=1e-10)
                u,s,v = la.svd(T,full_matrices=False,check_finite=False)
                L = s[0]*np.outer(u[:,0],v[0])
                R = T-L
                C = T-T.mean()
                # When DC is absent, C is simply T; DC removal is not by
                # itself evidence that a recovered direction is nontrivial.
                cu,cs,cv=la.svd(C,full_matrices=False,check_finite=False)
                mode = dict(T=T,L=L,R=R,C=C,u=u[:,0],v=v[0],
                            cu=cu[:,0],cv=cv[0],rank1_energy=float(s[0]**2),
                            centered_rank1_energy=float(cs[0]**2/np.linalg.norm(C)**2)
                                if np.linalg.norm(C)>1e-12 else np.nan,
                            dc_energy=float(T.size*T.mean()**2),
                            left_uniform=float(abs(u[:,0].sum())/np.sqrt(shape[0])),
                            right_uniform=float(abs(v[0].sum())/np.sqrt(shape[1])),
                            leading_gap_ratio=float(s[0]/s[1]) if s.size>1 and s[1]>0 else np.inf,
                            centered_gap_ratio=float(cs[0]/cs[1]) if cs.size>1 and cs[1]>0 else np.inf,
                            peak_row=int(np.unravel_index(abs(T).argmax(),shape)[0]),
                            peak_col=int(np.unravel_index(abs(T).argmax(),shape)[1]),
                            centered_W_cosine=cosine(C,matrix-matrix.mean()))
                assert cosine(mode["u"],r.left[k])>1-1e-6
                assert cosine(mode["v"],r.right[k])>1-1e-6
                modes.append(mode)
        runs.append(dict(r=r,modes=modes,shape=shape,
                         weight_mean=float(matrix.mean()),weight_std=float(matrix.std())))
    return runs, summary


def compare(a,b):
    A,B=a["modes"],b["modes"]
    full,left,right=tr._overlaps(a["r"],b["r"])
    assert full.shape==(len(A),len(B))
    direction=left*right
    orig_match=set(zip(*tr._match(full,left,right,.9)))
    dir_match=set(zip(*tr._match(direction,left,right,.9)))
    edges=[]
    for (i,x),(j,y) in product(enumerate(A),enumerate(B)):
        raw=float(np.vdot(x["T"],y["T"]))
        terms=[float(np.vdot(x[k],y[l])) for k,l in
               (("L","L"),("L","R"),("R","L"),("R","R"))]
        np.testing.assert_allclose(abs(raw),full[i,j],atol=1e-10)
        np.testing.assert_allclose(sum(terms),raw,atol=1e-10)
        dc=float(x["T"].size*x["T"].mean()*y["T"].mean())
        centered_dot=float(np.vdot(x["C"],y["C"]))
        np.testing.assert_allclose(dc+centered_dot,raw,atol=1e-10)
        edges.append(dict(mode_a=i+1,mode_b=j+1,full_cos=float(full[i,j]),
                          left_cos=float(left[i,j]),right_cos=float(right[i,j]),
                          rank1_cos=float(direction[i,j]),
                          centered_cos=cosine(x["C"],y["C"]),
                          centered_rank1_cos=cosine(x["cu"],y["cu"])*cosine(x["cv"],y["cv"]),
                          signed_full=raw,dc_dot=dc,centered_dot=centered_dot,
                          leading_dot=terms[0],left_cross=terms[1],right_cross=terms[2],
                          residual_dot=terms[3],original_match=(i,j) in orig_match,
                          directional_match=(i,j) in dir_match))
    n,m=len(A),len(B)
    # Principal-angle means can hide a dimension mismatch. Record dimensions
    # and numerical span ranks in addition to existing overlap summaries.
    def subspace(k):
        if not n or not m:
            return np.nan,0 if not n else np.linalg.matrix_rank(np.stack([x[k] for x in A])),0 if not m else np.linalg.matrix_rank(np.stack([x[k] for x in B]))
        X=np.stack([x[k] for x in A]).T
        Y=np.stack([y[k] for y in B]).T
        Qx,Qy=la.orth(X),la.orth(Y)
        # Trace(Px Py) normalized symmetrically penalizes extra directions.
        ov=float(2*np.linalg.norm(Qx.T@Qy,"fro")**2/(Qx.shape[1]+Qy.shape[1]))
        return ov,Qx.shape[1],Qy.shape[1]
    sl,rl1,rl2=subspace("u")
    sr,rr1,rr2=subspace("v")
    return dict(n_a=n,n_b=m,n_original=len(orig_match),n_directional=len(dir_match),
                left_span_cos=sl,right_span_cos=sr,
                left_rank_a=rl1,left_rank_b=rl2,right_rank_a=rr1,right_rank_b=rr2),edges


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--nperm",type=int,default=8)
    a=p.parse_args()
    torch.set_num_threads(2)
    seed=a.seed
    root=Path("runs")
    out=Path("null_results")
    out.mkdir(exist_ok=True)
    low=root/f"setol-seed-{seed}-lr-0.16"
    high=root/f"setol-seed-{seed}-lr-0.32"
    lc=json.loads((low/"config.json").read_text())
    hc=json.loads((high/"config.json").read_text())
    assert lc["init_sha256"]==hc["init_sha256"]
    def load(path,role):
        return np.load(path/f"{role}_weights.npz")["w0"].T.copy()
    W=load(high,"best")
    C=W.astype(float)-W.mean(dtype=float)
    rng=np.random.default_rng(96000+seed)
    def shuffle(w):
        return rng.permutation(w.ravel()).reshape(w.shape)
    # Exact-marginal null (same entries, different locations) is distinct
    # from a mean-matched Gaussian null.
    gauss=rng.standard_normal(W.shape)
    plant_base=rng.standard_normal(W.shape)
    plant_base-=plant_base.mean()
    plant_a=plant_base.copy()
    plant_b=plant_base.copy()
    plant_a[7,13]+=160
    plant_b[43,89]+=160
    # One deliberately repeated left coordinate, and equal-amplitude spikes
    # on different left/right coordinates: test collision / degeneracy.
    collision=plant_base.copy()
    collision[7,13]+=160
    collision[7,89]+=160
    degenerate=plant_base.copy()
    degenerate[7,13]+=160
    degenerate[43,89]+=160
    cases={
        "init":load(high,"initial"),
        "lr016":load(low,"best"),
        "lr032":W,
        "lr032_centered":C,
        "lr032_shuffle1":shuffle(W),
        "lr032_shuffle2":shuffle(W),
        "lr032_centered_shuffle":shuffle(C),
        "mean_gaussian":gauss*float(W.std())+float(W.mean()),
        "plant_a":plant_a,
        "plant_b":plant_b,
        "collision":collision,
        "degenerate":degenerate,
    }
    runs_by_case={}
    modes,edges,pairs=[],[],[]
    for name,w in cases.items():
        # Use the original PR analysis seed, so the first two permutations
        # can be cross-checked against the original published results.
        runs,summary=detect(w,hc["robustness_seed"],a.nperm)
        runs_by_case[name]=runs
        for i,r in enumerate(runs):
            if not r["modes"]:
                modes.append(dict(seed=seed,case=name,run=i+1,mode=0,
                                  n_traps=0,weight_mean=r["weight_mean"],
                                  weight_std=r["weight_std"]))
            for k,x in enumerate(r["modes"]):
                scalar={key:val for key,val in x.items() if np.isscalar(val)}
                modes.append(dict(seed=seed,case=name,run=i+1,mode=k+1,
                                  n_traps=len(r["modes"]),weight_mean=r["weight_mean"],
                                  weight_std=r["weight_std"],**scalar))
            if name=="lr032" and i<2 and r["modes"]:
                np.savez_compressed(out/f"seed{seed}_run{i+1}_traps.npz",
                    W=w,**{f"T{k+1}":x["T"] for k,x in enumerate(r["modes"])})
        for i,j in combinations(range(len(runs)),2):
            s,e=compare(runs[i],runs[j])
            meta=dict(seed=seed,case_a=name,case_b=name,run_a=i+1,run_b=j+1)
            pairs.append({**meta,**s})
            edges.extend({**meta,**row} for row in e)
            old=summary[(summary.run_1==i+1)&(summary.run_2==j+1)].iloc[0]
            assert s["n_original"]==old.n_matched
        # Write each case immediately so partial evidence survives failure.
        pd.DataFrame(modes).to_csv(out/"modes.csv",index=False)
        pd.DataFrame(edges).to_csv(out/"candidate_edges.csv",index=False)
        pd.DataFrame(pairs).to_csv(out/"pairs.csv",index=False)
        mm=pd.DataFrame(modes)
        mm=mm[(mm.case==name)&(mm["mode"]>0)]
        pp=pd.DataFrame(pairs)
        pp=pp[pp.case_a==name]
        ee=pd.DataFrame(edges)
        if not ee.empty:
            ee=ee[ee.case_a==name]
        print("CASE",name,"mean",float(w.mean()),"std",float(w.std()),
              "counts",[len(r["modes"]) for r in runs],
              "original_matches",int(pp.n_original.sum()),"direction_matches",int(pp.n_directional.sum()),flush=True)
        if len(mm):
            print("MODE_MEDIANS",name,mm[["rank1_energy","dc_energy","left_uniform","right_uniform","centered_rank1_energy","leading_gap_ratio","centered_W_cosine"]].median().to_json(),flush=True)
        if len(ee):
            print("EDGE_MEDIANS",name,ee[["full_cos","rank1_cos","centered_cos","centered_rank1_cos","dc_dot","leading_dot","residual_dot"]].median().to_json(),flush=True)
    # Cross-case negatives: a common DC direction may match different matrices.
    for left,right in [("plant_a","plant_b"),("lr032","lr032_shuffle1"),
                       ("lr032","lr032_shuffle2"),("lr032","mean_gaussian"),
                       ("plant_a","collision"),("plant_a","degenerate")]:
        subset=[]
        for i,j in product(range(a.nperm),repeat=2):
            s,e=compare(runs_by_case[left][i],runs_by_case[right][j])
            meta=dict(seed=seed,case_a=left,case_b=right,run_a=i+1,run_b=j+1)
            pairs.append({**meta,**s})
            subset.extend({**meta,**row} for row in e)
        edges.extend(subset)
        if subset:
            f=pd.DataFrame(subset)
            print("CROSS",left,right,"n_edges",len(f),
                  "medians",f[["full_cos","rank1_cos","centered_cos","centered_rank1_cos"]].median().to_json(),
                  "original",int(f.original_match.sum()),"directional",int(f.directional_match.sum()),flush=True)
    pd.DataFrame(edges).to_csv(out/"candidate_edges.csv",index=False)
    pd.DataFrame(pairs).to_csv(out/"pairs.csv",index=False)
    (out/"protocol.json").write_text(json.dumps(dict(seed=seed,nperm=a.nperm,
        analyzer_sha="a3411db11b299f3a2ac16164e938da00b0d772e5",
        source_run=49064333418,initial_sha256=hc["init_sha256"],
        cases=list(cases)),indent=2))


if __name__=="__main__":
    main()
