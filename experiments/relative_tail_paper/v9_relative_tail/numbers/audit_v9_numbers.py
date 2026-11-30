"""Compare v9's published rule with the relative-tail rule from the same three layer fits."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


KEY = ["cohort", "seed", "batch", "rate", "arm", "epoch"]
METHODS = {"v9": "square_root_k", "new":"relative_k_over_N"}


def estimates(fits, method):
    scale = np.sqrt(fits.k_pl) if method == "v9" else fits.k_pl/fits.M
    wt = scale/(fits.D+0.02)
    f = fits.assign(weight=wt)
    f["share"] = wt/f.groupby(KEY).weight.transform("sum")
    f["weighted_slope"] = f.share*f.alpha_layer
    f["model"] = f.groupby(KEY).weighted_slope.transform("sum")
    assert np.allclose(f.groupby(KEY).share.sum(),1)
    return f


def rank_one(models, key, score):
    # v9 uses accuracy and uses closeness to 2 if two checkpoints have identical accuracy.
    scores = models.sort_values([score,"dist","seed","epoch"], ascending=[False,True,True,True])
    return scores.groupby(key,as_index=False).head(1)


def summarize(fits, metrics, method):
    f=estimates(fits,method)
    m=f.drop_duplicates(KEY)[KEY+["model","test_accuracy_pct"]].merge(metrics,on=KEY,validate="one_to_one")
    m["dist"]=m.model.sub(2).abs()
    m["dataset"]=m.cohort.replace({"Digits sweep":"Digit MNIST","Fashion original":"Fashion-MNIST","Fashion continuation":"Fashion-MNIST"})
    m["n_correct"]=np.rint(m.test_accuracy_pct*100).astype(int)
    group=m.query("epoch==120 and batch==256 and rate==1").groupby(["cohort","seed"]).filter(lambda g:len(g)==3)
    assert len(group)==3*(2+3+5)
    central=group.groupby(["cohort","arm"]).agg(
        mean_alpha=("model","mean"),seed_sem=("model","sem"),accuracy=("test_accuracy_pct","mean")).reset_index()
    cw=group.query("cohort=='Digits sweep'").pivot(index="seed",columns="arm",values="model")
    central_layers=f.merge(group[KEY],on=KEY).groupby(["cohort","arm","layer"]).agg(
        layer_mean=("alpha_layer","mean"),weightshare=("share","mean")).reset_index()
    stable=m.query("cohort=='Digits sweep' and epoch==120 and not (batch==128 and rate==2)")
    pairs=stable.pivot(index=["seed","batch","rate"],columns="arm",values=["model","test_accuracy_pct"])
    a=pairs["model","adamw"]
    b=pairs["model","magnitude_graft"]
    closer=(b-2).abs() < (a-2).abs()
    up=pairs["test_accuracy_pct","magnitude_graft"]>pairs["test_accuracy_pct","adamw"]
    stable_summary=pd.DataFrame([dict(pairs=len(pairs),higher=int((b>a).sum()),closer=int(closer.sum()),
        closer_and_more_accurate=int((closer&up).sum()),more_accurate=int(up.sum()))])
    test=rank_one(m,["dataset","arm"],"n_correct")
    val=rank_one(m.query("epoch==120"),["cohort"],"validation_accuracy_pct")
    winners=m[(m.arm=="magnitude_graft") & (m.dataset=="Fashion-MNIST") & (m.n_correct==9026)]
    return dict(central=central,central_digit_by_seed=cw.reset_index(),layer_shares=central_layers,stable_pairs=stable_summary,
                test_winners=test,validation_winners=val,fashion_modified_tie=winners)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mlp-data",required=True,type=Path,help="directory containing layers.csv.gz and metrics.csv.gz")
    parser.add_argument("--muon-rows",required=True,type=Path,help="published_mnist_muon_rows.csv")
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    out=args.output
    out.mkdir(exist_ok=True,parents=True)
    fits=pd.read_csv(args.mlp_data/"layers.csv.gz")
    metrics=pd.read_csv(args.mlp_data/"metrics.csv.gz")
    assert fits.layer.nunique()==3 and fits.groupby(KEY).size().eq(3).all()
    assert len(fits)==3510 and not fits.duplicated(KEY+["layer"]).any()
    assert fits.groupby("layer").M.unique().to_dict()["fc3"].tolist()==[10]
    summaries={name:summarize(fits,metrics,name) for name in METHODS}
    for key in summaries["v9"]:
        both=pd.concat([data[key].assign(rule=METHODS[name]) for name,data in summaries.items()],ignore_index=True)
        both.to_csv(out/f"{key}.csv",index=False,float_format="%.9g")
    # Ground unchanged Muon text in the recorded per-layer exponents.
    muon=pd.read_csv(args.muon_rows).query("optimizer=='muon' and epoch in [200,500]").copy()
    fields=["alpha_fc1","alpha_fc2","alpha_fc3"]
    muon["equal_layer_mean"]=muon[fields].mean(axis=1)
    muon["sd_across_layers"]=muon[fields].std(axis=1,ddof=1)
    muon[["epoch",*fields,"equal_layer_mean","sd_across_layers","test_accuracy"]].to_csv(out/"muon_unchanged.csv",index=False,float_format="%.9g")
    hidden=fits.query("epoch==120 and layer in ['fc1','fc2']").copy()
    hidden["gap"]=hidden.k_erg-hidden.k_pl
    hidden["slope_above"]=hidden.alpha_layer>2
    hidden["sign_correct"]=np.where(hidden.slope_above,hidden.gap>0,hidden.gap<0)
    sign=hidden.groupby(["arm","slope_above"]).agg(correct=("sign_correct","sum"),total=("sign_correct","size")).reset_index()
    assert len(hidden)==536 and int(sign.query("slope_above").correct.sum())==246 and int(sign.query("not slope_above").correct.sum())==133
    sign.to_csv(out/"gap_signs_unchanged.csv",index=False)
    near=hidden[np.abs(hidden.alpha_layer-2)<.01]
    assert len(near)==30 and (near.gap.min(),near.gap.max())==(-53,68)
    assert summaries["v9"]["stable_pairs"].iloc[0][["higher","closer","closer_and_more_accurate"]].tolist()==[39,23,16]
    assert summaries["new"]["stable_pairs"].iloc[0][["higher","closer","closer_and_more_accurate"]].tolist()==[27,14,10]
    for name,expected in [("v9",5),("new",1)]:
        b=summaries[name]["central_digit_by_seed"]
        assert (b.magnitude_graft.sub(2).abs()<b.adamw.sub(2).abs()).sum()==expected
    print("Verified 3,510 layer fits in 1,170 checkpoints, 40 stable digit pairs, both Muon means and 536 hidden-layer gap signs.")


if __name__=="__main__":
    main()
