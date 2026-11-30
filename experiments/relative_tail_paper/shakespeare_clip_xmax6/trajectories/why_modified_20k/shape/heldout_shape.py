"""Test whether curvature of a layer's spectrum generalizes across training seeds."""
import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

CONDITIONS = (("modified",20000),("sgdm",20000),("sgdm",33000),("native",20000),
              ("modified",40000),("modified",60000),("modified",80000),("modified",100000))


def piece(y, cut):
    n2 = (y > cut).sum()
    n1 = len(y)-n2
    e1 = np.minimum(y,cut).sum()
    e2 = np.maximum(y-cut,0).sum()
    return n1/e1,n2/e2


def scores(y, a, b, cut):
    high = y>cut
    return np.where(high,np.log(b),np.log(a)) - a*np.minimum(y,cut) - b*np.maximum(y-cut,0)


def train(x):
    one = 1/x.mean()
    fits=[]
    for cut in np.quantile(x,np.linspace(.35,.90,23)):
        a,b=piece(x,cut)
        fits.append((scores(x,a,b,cut).mean(),cut,a,b))
    _,cut,a,b=max(fits)
    return one,cut,a,b


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    result=[]
    with ZipFile(args.source/"spectra.zip") as archive:
        for arm,step in CONDITIONS:
            by_layer={}
            for seed in range(1340,1345):
                name=f"spectra/{arm}_{seed}_{step}.npz"
                with np.load(BytesIO(archive.read(name))) as p:
                    for layer in p:
                        by_layer.setdefault(layer,{})[seed]=np.sort(p[layer][p[layer]>1e-5])
            for layer,values in by_layer.items():
                for fraction in (.25,.50,.90):
                    # Use common absolute ranks across seeds of this layer.
                    k=round(fraction*min(map(len,values.values())))
                    ratios={s:np.log(v[-k+1:]/v[-k]) for s,v in values.items()}
                    for seed,v in ratios.items():
                        pooled=np.concatenate([y for other,y in ratios.items() if other!=seed])
                        single,cut,b1,b2=train(pooled)
                        score_single=np.log(single)-single*v
                        score_piece=scores(v,b1,b2,cut)
                        result.append(dict(arm=arm,step=step,layer=layer,seed=seed,tail_fraction=fraction,
                            k=k,one_alpha=1+single,break_ratio=np.exp(cut),lower_alpha=1+b1,upper_alpha=1+b2,
                            positive=score_piece.mean()>score_single.mean(),
                            score_one=score_single.mean(),score_piece=score_piece.mean(),
                            gain=score_piece.mean()-score_single.mean()))
    data=pd.DataFrame(result)
    data.to_csv(args.output/"shape_by_layer_seed.csv",index=False,float_format="%.10g")
    layers=data.groupby(["arm","step","tail_fraction","layer"]).agg(mean_gain=("gain","mean"),
                    seeds_improved=("positive","sum"),median_upper=("upper_alpha","median"),median_lower=("lower_alpha","median"))
    layers.to_csv(args.output/"shape_by_layer.csv",float_format="%.10g")
    summ=layers.reset_index().groupby(["arm","step","tail_fraction"]).agg(layers=("layer","size"),
        n_positive_mean=("mean_gain",lambda x:(x>0).sum()),n_better_all_seeds=("seeds_improved",lambda x:(x==5).sum()),
        median_gain=("mean_gain","median"))
    summ.to_csv(args.output/"shape_summary.csv",float_format="%.10g")
    print(summ.reset_index().query('tail_fraction==.5').to_string(index=False))


if __name__=="__main__":
    main()
