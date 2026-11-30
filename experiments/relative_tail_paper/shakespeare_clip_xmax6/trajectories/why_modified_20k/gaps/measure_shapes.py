"""Describe top eigenvalue spacings and concentration for 100 Shakespeare snapshots."""
import argparse
from pathlib import Path
from io import BytesIO
from math import comb, fsum
from zipfile import ZipFile

import numpy as np
import pandas as pd


ARM_NAMES={"sgdm":"SGD with momentum","native":"AdamW","modified":"Modified AdamW"}
FAMILY={"attn.c_attn":"Attention QKV","attn.c_proj":"Attention output",
        "mlp.c_fc":"MLP expansion","mlp.c_proj":"MLP projection"}


def family(layer):
    if layer=="transformer.wte.weight":
        return "Token / output"
    if layer=="transformer.wpe.weight":
        return "Position"
    return FAMILY[".".join(layer.split(".")[3:5])]


def pareto_reference(v,k):
    # For a fixed set of iid Pareto tail variates, rank-adjusted log spacings
    # normalized by their sum have a uniform Dirichlet distribution. The
    # selection of xmin from these spectra makes this a descriptive benchmark.
    spacings=-np.diff(np.log(v[:int(k)]))
    z=np.arange(1,len(spacings)+1)*spacings
    shares=z/z.sum()
    m=len(shares)
    def maximum_probability(sample):
        q=len(sample)
        h=max(sample)
        terms=[(-1)**(i+1)*comb(q,i)*max(1-i*h,0.)**(m-1)
               for i in range(1,q+1)]
        return np.clip(fsum(terms),0,1)
    return dict(pareto_rank1=maximum_probability(shares[:1]),
                pareto_top6=maximum_probability(shares[:6]),
                pareto_ranks_2_to_6=maximum_probability(shares[1:6]))


def measure(root):
    fits=pd.read_csv(root/"layer_fits.csv")
    keys=["arm","step","seed","layer"]
    raw=fits[fits["mode"].eq("off")].set_index(keys)
    strict=fits[fits["mode"].eq("strict_six")].set_index(keys)
    table=raw[["alpha","D","N","xmin","k_retained"]].join(
        strict[["actual_removed","alpha"]],lsuffix="_raw",rsuffix="_strict",validate="one_to_one").reset_index()
    out=[]
    with ZipFile(root/"spectra.zip") as archive:
        for (arm,step,seed),group in table.groupby(keys[:3]):
            filename=f"spectra/{arm}_{seed}_{step}.npz"
            with np.load(BytesIO(archive.read(filename)),allow_pickle=False) as spectra:
                assert set(spectra.files)==set(group.layer) and len(group)==18
                for fit in group.itertuples():
                    v=np.sort(spectra[fit.layer])[::-1].astype(float)
                    assert v.size==fit.N and (v>=0).all() and v[12]>0
                    assert np.isclose(v[int(fit.k_retained)-1],fit.xmin,rtol=2e-8)
                    ratio=v[:12]/v[1:13]
                    # For iid Pareto order statistics, r * log ratio removes the
                    # rank trend. No null assumption is needed for the empirical contrasts.
                    rgap=np.arange(1,13)*np.log(ratio)
                    trace=v.sum()
                    rem=int(fit.actual_removed)
                    row=dict(arm=arm,step=step,seed=seed,layer=fit.layer,family=family(fit.layer),
                             n_eigs=len(v),k_raw=fit.k_retained,alpha_raw=fit.alpha_raw,
                             alpha_strict=fit.alpha_strict,removed=rem,raw_D=fit.D,
                             crossing=fit.alpha_raw>=2>fit.alpha_strict,
                             trace_share_1=v[0]/trace,trace_share_6=sum(v[:6])/trace,
                             removed_trace_share=sum(v[:rem])/trace,max_ratio_rank=int(np.argmax(ratio[:6]))+1,
                             max_rank_adjusted_rank=int(np.argmax(rgap[:6]))+1)
                    row.update(pareto_reference(v,fit.k_retained))
                    for rank in range(1,7):
                        row[f"ratio_{rank}"]=ratio[rank-1]
                        row[f"local_{rank}"]=rgap[rank-1]/np.median(rgap[rank:rank+4])
                    if rem:
                        row["boundary_ratio"]=row[f"ratio_{rem}"]
                        row["boundary_local"]=row[f"local_{rem}"]
                        row["boundary_at_largest_ratio"]=rem==row["max_ratio_rank"]
                    out.append(row)
    matrix=pd.DataFrame(out)
    assert len(matrix)==1800
    return matrix


def median_summaries(matrix):
    keys=["arm","step","seed"]
    def one(q):
        a=q[q.removed.gt(0)]
        return dict(n=len(q),n_changed=len(a),top_ratio=q.ratio_1.median(),
                    top_share=q.trace_share_1.median(),top6_share=q.trace_share_6.median(),
                    boundary_ratio=a.boundary_ratio.median(),boundary_local=a.boundary_local.median(),
                    boundary_local_over2=int(a.boundary_local.gt(2).sum()),
                    boundary_at_largest=int(a.boundary_at_largest_ratio.eq(True).sum()),
                    removed_share=a.removed_trace_share.median())
    return pd.DataFrame([dict(zip(keys,k))|one(q) for k,q in matrix.groupby(keys)])


def matched(matrix):
    """Use precisely the candidate rank from modified 20k on every comparison spectrum."""
    chosen=matrix[(matrix.arm=="modified")&(matrix.step==20000)&matrix.removed.gt(0)]
    reference=matrix.set_index(["arm","step","seed","layer"])
    rows=[]
    for f in chosen.itertuples():
        r=f.removed
        for arm,step in [("modified",20000),("sgdm",20000),("sgdm",33000),("native",20000)]:
            record=reference.loc[(arm,step,f.seed,f.layer)]
            ratio=record[f"ratio_{r}"]; local=record[f"local_{r}"]
            rows.append(dict(seed=f.seed,layer=f.layer,family=f.family,rank=r,arm=arm,step=step,
                clipped_here=record.removed>0,removed_here=record.removed,
                ratio=ratio,local=local,top_ratio=record.ratio_1,top_share=record.trace_share_1,
                top6_share=record.trace_share_6,
                paired_log_ratio=np.log(getattr(f,f"ratio_{r}")/ratio),
                paired_log_local=np.log(getattr(f,f"local_{r}")/local),
                paired_log_top_ratio=np.log(f.ratio_1/record.ratio_1),
                paired_top_share_delta=f.trace_share_1-record.trace_share_1,
                paired_top6_share_delta=f.trace_share_6-record.trace_share_6))
    m=pd.DataFrame(rows)
    assert len(m)==36*4
    return m


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--output",type=Path,default=Path(__file__).resolve().parent)
    args=p.parse_args()
    z=measure(args.source)
    m=matched(z)
    cols=["ratio_1","trace_share_1","trace_share_6"]
    fixed=z[z.step.isin([20000,40000,60000,80000,100000])].pivot(
        index=["step","seed","family","layer"],columns="arm",values=cols)
    contrasts=[]
    for comp in ["sgdm","native"]:
        for (step,seed,fam,name),v in fixed.iterrows():
            contrasts.append(dict(comparator=comp,step=step,seed=seed,family=fam,layer=name,
                log_top_ratio=np.log(v["ratio_1","modified"]/v["ratio_1",comp]),
                top_share_delta=v["trace_share_1","modified"]-v["trace_share_1",comp],
                top6_share_delta=v["trace_share_6","modified"]-v["trace_share_6",comp]))
    paired=pd.DataFrame(contrasts)
    for name,frame in [("matrix_shapes",z),("seed_shapes",median_summaries(z)),
                       ("modified20k_boundary_pairs",m),("matched_shape_differences",paired)]:
        frame.to_csv(args.output/(name+".csv"),index=False,float_format="%.11g")


if __name__=="__main__":
    main()
