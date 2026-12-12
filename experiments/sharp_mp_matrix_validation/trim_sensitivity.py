"""Paired largest-mode sensitivity on the original deterministic matrix draws.
Generator copied verbatim from run.py blob 1a503af986c23737a777fcb4ecc3eb3f94a1c727.
Usage: python trim_sensitivity.py ARTIFACT_DIRECTORY OUTPUT_DIRECTORY [--all]
Default uses rep=0 from every experimental cell, without outcome selection.
No change to the primary estimator or existing run.
"""
import argparse,json,zipfile,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"power_law_fit"))
import grid
def matrix(rng,case,a,f,s):
    g=rng.normal(size=(m,n))/np.sqrt(n)
    k=max(2,int(m*f))
    if case=="gaussian": return g
    if case=="uniform": return rng.uniform(-np.sqrt(3),np.sqrt(3),(m,n))/np.sqrt(n)
    if case=="student": return rng.standard_t(3,(m,n))/np.sqrt(3*n)
    if case=="lognormal_entries": return rng.choice([-1,1],(m,n))*rng.lognormal(0,1,(m,n))/np.sqrt(n*np.exp(2))
    if case=="correlated": return np.linalg.cholesky(.8**np.abs(np.subtract.outer(np.arange(m),np.arange(m))))@g
    if case=="spikes": k=3
    u=np.linalg.qr(rng.normal(size=(m,k)))[0];v=np.linalg.qr(rng.normal(size=(n,k)))[0]
    if case=="spikes": d=np.full(k,s)
    elif case=="lognormal_signal": d=s*np.exp(rng.normal(0,.7,k))
    elif case=="bounded_signal": d=s*rng.uniform(1,3,k)
    elif case=="multiplicative":
        # Geometric stopping of multiplicative gains gives asymptotic Pareto squared gains.
        rate=1.; step=.25; p=1-np.exp(-(a-1)*step)
        d=s*np.exp(.5*step*(rng.geometric(p,k)-1))
        return (np.eye(m)+ (u*(d-1))@u.T)@g
    else: d=s*np.sqrt(1+rng.pareto(a-1,k))
    if case=="orthogonal_signal":
        # Independent Gaussian matrix on complementary row and column subspaces.
        return (np.eye(m)-u@u.T)@g@(np.eye(n)-v@v.T)+(u*d)@v.T
    return g+(u*d)@v.T
cases=["gaussian","uniform","student","lognormal_entries","correlated","spikes","lognormal_signal","bounded_signal","orthogonal_signal","additive_signal","multiplicative"]

def main():
    global m,n
    p=argparse.ArgumentParser();p.add_argument("src",type=Path);p.add_argument("out",type=Path);p.add_argument("--all",action="store_true");a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/"trim_pairs.jsonl").open("w") as fp:
        for path in sorted(a.src.glob("*.zip")):
            with zipfile.ZipFile(path) as z:
                if "fits.jsonl" not in z.namelist():continue
                for line in z.read("fits.jsonl").splitlines():
                    row=json.loads(line)
                    if not a.all and row["rep"]!=0:continue
                    m,n=row["m"],row["n"];q=n//m
                    alpha=row["alpha_generator"] if row["alpha_generator"] is not None else 2.
                    f,s,r,shard,case=row["fraction"],row["scale"],row["rep"],row["shard"],row["case"]
                    rng=np.random.default_rng(np.random.SeedSequence([m,q,shard,cases.index(case),int(alpha*100),int(f*100),int(s),r]))
                    w=matrix(rng,case,alpha,f,s)
                    lam=np.linalg.svd(w,compute_uv=False)**2
                    row["top_gap"]=float(lam[0]/lam[1])
                    row["gram_trace_rel_error"]=float(abs(lam.sum()-np.sum(w*w))/lam.sum())
                    row["recomputed_untrimmed"]={}
                    row["forced_trimmed"]={}
                    # Same one-mode deletion for all hypotheses. Do not compare
                    # raw trimmed objective with the original untrimmed objective.
                    for family in ("sharp","mp","lognormal"):
                        cfg=(family,"effective","free","survival_slope")
                        for key,x in (("recomputed_untrimmed",lam),("forced_trimmed",lam[1:])):
                            try: row[key][family]=grid.fit(x,(m,n),cfg)
                            except Exception as e:row[key][family]={"error":str(e)}
                    row["finger_candidate"]=row["top_gap"]>5
                    fp.write(json.dumps(row,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist())+"\n");fp.flush()
if __name__=="__main__":main()
