"""Trap-only replay of frozen weights; does not repeat any estimator fits.
Fix invalid max_evals > max_N in original experiment caller. Use artifact raw
SVD indices, not the legacy list's possibly ambiguous indexing convention.
The production WeightWatcher package is unmodified.
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import precision
from precision import emit

def trap_stability(w,ident,out):
    """Use WW's existing detector. Restore each shuffled rank-one matrix to
    the original coordinates, then take its SVD and compare original modes.
    Five independent shuffles; no trap inferred from eigenvalues alone."""
    import torch, weightwatcher as ww
    from weightwatcher.trap_analysis import analyze_traps
    w=np.asarray(w,dtype=np.float64)
    model=torch.nn.Sequential(torch.nn.Linear(w.shape[1],w.shape[0],bias=False,dtype=torch.float64))
    with torch.no_grad(): model[0].weight.copy_(torch.from_numpy(w.copy()))
    u,s,vh=np.linalg.svd(w,full_matrices=False)
    seeds=(19,37,59,83,107)
    variants=[]
    for seed in seeds:
        try:
            watcher=ww.WeightWatcher(model=model)
            rows,state=analyze_traps(watcher,model=model,min_evals=1,max_evals=50000,
                rng=seed,return_artifacts=True,trap_burden=False,
                compute_original_basis=False,compute_original_trap_svd=False,
                compute_full_bulk_reference=False,plot=False)
            layers=list((state or {}).get("layers",{}).values())
            if len(layers)!=1:raise ValueError("expected one inspected layer")
            layer=layers[0]; p=np.asarray(layer["permuted_ids"],int)
            assert np.array_equal(np.sort(p),np.arange(w.size))
            U,S,V=layer["U_perm"],layer["S_perm"],layer["Vh_perm"]
            def undo(a):
                q=np.empty(a.size);q[p]=a.ravel()
                return q.reshape(a.shape)
            r=len(S)
            # The full SVD may have square U/Vh on rectangular matrices.
            U=np.asarray(U)[:,:r]; V=np.asarray(V)[:r,:]
            assert U.shape[1]==V.shape[0]==r
            orig=undo((U*S)@V)
            if orig.shape!=w.shape:
                if orig.T.shape!=w.shape:raise ValueError("shape mismatch")
                transpose=True
            else:transpose=False
            orig=orig.T if transpose else orig
            scale=np.vdot(w,orig)/np.vdot(w,w)
            np.testing.assert_allclose(orig,scale*w,rtol=2e-5,atol=2e-7*np.max(np.abs(orig)))
            candidates=[]
            for ix in [int(i) for i in layer["trap_mode_indices"]]:
                t=undo(S[ix]*np.outer(U[:,ix],V[ix,:]))
                if transpose:t=t.T
                a,sv,b=np.linalg.svd(t,full_matrices=False)
                left=np.abs(u.T@a[:,0])**2;right=np.abs(vh@b[0,:])**2
                mode=int(np.argmax(left*right))
                candidates.append(dict(seed=seed,trap_index=int(ix),mode=mode,left_mode=int(left.argmax()),
                    right_mode=int(right.argmax()),left_mass=float(left[mode]),right_mass=float(right[mode]),
                    trap_leading_energy=float(sv[0]**2/np.sum(sv**2)),u=a[:,0],v=b[0,:]))
            variants.append((seed,candidates))
            emit(out/"trap_runs.jsonl",dict(case=ident,seed=seed,status="ok",traps=len(candidates),permutation_fingerprint=layer["permute_fingerprint"]))
        except Exception as e:
            import traceback
            emit(out/"trap_runs.jsonl",dict(case=ident,seed=seed,status=repr(e),traps=None,traceback=traceback.format_exc()))
            print(traceback.format_exc(),flush=True)
    for seed,candidates in variants:
        for a in candidates:
            others=[]
            for seed2,c2 in variants:
                if seed2==seed:continue
                # Match using original-basis vector similarity, not shuffled index.
                if c2:
                    b=max(c2,key=lambda b:float(np.dot(a["u"],b["u"])**2*np.dot(a["v"],b["v"])**2))
                    others.append(dict(other_seed=seed2,other_mode=b["mode"],
                       same_original_mode=a["mode"]==b["mode"],
                       left_overlap=float(np.dot(a["u"],b["u"])**2),
                       right_overlap=float(np.dot(a["v"],b["v"])**2)))
                else:others.append(dict(other_seed=seed2,other_mode=None,same_original_mode=False,left_overlap=0.,right_overlap=0.))
            emit(out/"traps.jsonl",dict(case=ident,**{k:v for k,v in a.items() if k not in ("u","v")},matches=others))

def process(row,out,ident,w=None,do_traps=False):
    if w is not None and do_traps:
        trap_stability(w,ident,out)

def smoke():
    out=Path("output");out.mkdir(exist_ok=True)
    with np.load("inputs/verified_weights.npz",allow_pickle=False) as z:
        for i,key in enumerate(sorted(z.files)[:2]):
            trap_stability(z[key],f"archived-{i}",out)
    rng=np.random.default_rng(813)
    for shape in [(64,64),(64,192)]:
        w=rng.normal(size=shape)/np.sqrt(shape[1])
        trap_stability(w,f"null-{shape}",out)
        w[0,0]+=10
        trap_stability(w,f"spike-{shape}",out)
    d=pd.read_json(out/"trap_runs.jsonl",lines=True)
    d.to_csv(out/"trap_runs.csv",index=False)
    if (out/"traps.jsonl").exists():
        pd.read_json(out/"traps.jsonl",lines=True).to_csv(out/"traps.csv",index=False)
    print(d[["case","seed","status","traps"]].to_string(index=False))
    assert len(d)==30 and d.status.eq("ok").all()
    assert d.groupby("case").permutation_fingerprint.nunique().eq(5).all()
    assert d[d.case.str.startswith("spike")].traps.sum()>0
    print("PASS: 30 validated original-basis detector calls; five distinct permutations per matrix")

if __name__=="__main__":
    if sys.argv[1:]==["smoke"]:smoke()
    else:
        precision.process=process
        precision.main()
