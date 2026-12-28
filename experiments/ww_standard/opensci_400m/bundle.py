"""Audit all eight Open-Sci 400M series and publish complete data and figures."""
import subprocess
import sys
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from audit import audit
from figures import comparison, per_dataset
from inputs import ROOT, RUN, HF_REPO, PREFIX, digest
from run import PLAN, plans

RESULTS = Path("results")
EXPORT = Path("release")
PUBLIC = f"https://huggingface.co/datasets/{HF_REPO}/tree/main/{PREFIX}"
LABELS = {name: data["label"] for name,data in PLAN["series"].items()}
MATRIX_COLS = ["tag","step","ww_block","ww_role","ww_estimator","status","alpha",
               "gram_effective_rank","num_traps","ERG_gap","ERG_gap_old","ERG_gap_new",
               "M","N","num_pl_spikes","sigma","D","xmin","xmax","stable_rank","lambda_max","ww_error","fit_ok","constant","test_ppl"]
EST = ["MLE", "Slope-MP"]


SHARED = sorted(set.intersection(*[{int(x["tag"][5:]) for x in src["rows"] if x["tag"]!="main"}
                                  for src in PLAN["series"].values()]))[1:]


def manifest(folder):
    lines = []
    for f in sorted(folder.rglob("*")):
        if f.is_file() and f != folder/"SHA256SUMS":
            lines.append(f"{digest(f)}  {f.relative_to(folder)}\n")
    (folder/"SHA256SUMS").write_text("".join(lines))


def report_one(slug, pins):
    label = LABELS[slug]
    root = ROOT / slug
    folder = RESULTS / slug
    folder.mkdir(parents=True, exist_ok=True)
    scores, matrices, means, trends = audit(pins,root)
    records = []
    for i, row in enumerate(pins):
        rec = json.loads((root / str(i) / "record.json").read_text())
        r = rec["checkpoint"]
        assert r["sha"] == row["sha"] and r["config_blob"] == row["config_blob"]
        assert r["publisher_iteration"] == (row["tag"] if row["step"] is not None else "iter_0073243"), (label,row["tag"],r["publisher_iteration"])
        records.append(rec)
    for frame in (scores, matrices, means, trends):
        frame.insert(0, "dataset", label)
        if "step" in frame:
            frame.insert(frame.columns.get_loc("step")+1, "publisher_step", frame.step.fillna(PLAN["series"][slug]["release_step"]))
    scores["source_sha256"] = [p["expected_lfs"] for p in pins]
    scores["valid_mle"] = scores.tag.map(matrices[matrices.ww_estimator=="MLE"].groupby("tag").fit_ok.sum())
    scores["valid_slope_mp"] = scores.tag.map(matrices[matrices.ww_estimator=="Slope-MP"].groupby("tag").fit_ok.sum())
    scores["traps"] = scores.tag.map(matrices[matrices.ww_estimator=="MLE"].groupby("tag").num_traps.sum())
    scores["plotted"] = scores.step.gt(scores.step.min()).fillna(False)
    scores.to_csv(folder/"scores.csv",index=False)
    means.to_csv(folder/"means.csv",index=False)
    trends.to_csv(folder/"trends.csv",index=False)
    matrices[MATRIX_COLS].to_csv(folder/"matrices.csv.gz",index=False,compression={"method":"gzip", "mtime":0})
    per_dataset(means,matrices,label,folder)
    dest = EXPORT/slug
    dest.mkdir(parents=True,exist_ok=True)
    matrices.to_parquet(dest/"metrics.parquet",index=False,compression="zstd")
    for f in ("scores.csv","means.csv","trends.csv"):
        shutil.copyfile(folder/f,dest/f)
    with (dest/"records.jsonl").open("w") as fp:
        for r in records:
            fp.write(json.dumps(r, separators=(",",":"),allow_nan=False)+"\n")
    with zipfile.ZipFile(dest/"checkpoints.zip","w",zipfile.ZIP_DEFLATED) as z:
        for i,r in enumerate(pins):
            for name in ["metrics.parquet","record.json"]:
                z.write(root/str(i)/name, arcname=r["tag"]+"/"+name)
    manifest(dest)
    stats = {"dataset":label, "slug":slug, "releases":len(scores), "numbered":len(scores)-1,
             "plotted":int(scores.plotted.sum()),"valid_mle":int(scores.valid_mle.sum()),
             "valid_slope_mp":int(scores.valid_slope_mp.sum()),"expected_per_estimator":len(scores)*155,
             "flags":int(scores["flags"].sum()),"ppl_72000":scores.loc[scores.step.eq(72000),"test_ppl"].item(),
             "release_ppl":scores.loc[scores.tag.eq("main"),"test_ppl"].item()}
    stats["diagnostic_flags_with_valid_alpha"]=int((matrices.fit_ok & matrices.ww_error.fillna("").ne("")).sum())
    best = scores.loc[scores.test_ppl.idxmin()]
    stats.update(best_tag=best.tag,best_ppl=best.test_ppl)
    for est in EST:
        sub = matrices[matrices.ww_estimator == est]
        short = "mle" if est=="MLE" else "slope"
        for role in ("K","Q","K+Q","native"):
            k = f"{short}_{role}"
            g = means[(means.estimator==est)&(means.scope==role)]
            main = g[g.tag.eq("main")].iloc[0]
            stats[k+"_release"]=main.gram_weighted
            stats[k+"_n"]=int(main.weighted_valid)
            numbered = g.loc[g.step.notna()].sort_values("step")
            common = numbered[numbered.step.isin(SHARED)]
            assert list(common.step)==SHARED
            stats[k+"_rho_common"] = spearmanr(common.gram_weighted,common.ppl).statistic
            late = numbered.set_index("step").reindex(range(60000,72001,2000))
            assert len(late)==7
            stats[k+"_60000"]=late.gram_weighted.iloc[0]
            stats[k+"_72000"]=late.gram_weighted.iloc[-1]
            stats[k+"_decreases"]=int(np.sum(np.diff(late.gram_weighted)<0))
            stats[k+"_observed_transitions"]=int(np.isfinite(np.diff(late.gram_weighted)).sum())
            stats[k+"_change_fixed"]=late.fixed_weighted.iloc[-1]-late.fixed_weighted.iloc[0]
            stats[k+"_decreases_fixed"]=int(np.sum(np.diff(late.fixed_weighted)<0))
            stats[k+"_fixed_n"]=int(late.fixed_n.min())
            stats[k+"_rho"]=trends[(trends.estimator==est)&(trends.scope==role)].rho_gram_weighted.item()
        for key in ["Q","K"]:
            stats[short+"_"+key+"_misses"]=int((~sub.fit_ok & sub.ww_role.eq(key)).sum())
    print("AUDITED",label,len(scores),stats["valid_mle"],stats["valid_slope_mp"],stats["release_ppl"],flush=True)
    note = f"""# Open-Sci 400M on {label}

{len(scores)-1} numbered checkpoints and one release passed the 16,384-target WikiText-2 test. Release perplexity was **{stats['release_ppl']:.3f}**. The lowest measured perplexity was **{best.test_ppl:.3f}** at `{best.tag}`.

[Scores](scores.csv) · [Means](means.csv) · [Trends](trends.csv) · [Matrix table](matrices.csv.gz) · [Model](https://huggingface.co/{pins[0]['repo']})

## Training curves

![Training through the final numbered checkpoint](training.jpg)

## Mean α against test perplexity

![Test perplexity plotted against mean alpha](perplexity.jpg)

## Variation among blocks

![Block quartiles and means](blocks.jpg)

## Final release by block

![Final keys and queries](release.jpg)

## Individual matrices

![Per-block keys and queries](layers.jpg)

[All training sets and protocol](../../README.md)
"""
    (folder/"README.md").write_text(note)
    return stats, scores, means, trends


def build():
    from writeup import writeup
    for d in (RESULTS,EXPORT):
        d.mkdir(exist_ok=False)
    groups = plans()
    parts = [report_one(slug,pins) for slug,pins in groups.items()]
    stats = pd.DataFrame([p[0] for p in parts])
    scores, means, trends = [pd.concat([p[i] for p in parts],ignore_index=True) for i in (1,2,3)]
    assert len(scores)==scores.tensor_sha256.nunique()==scores.revision.nunique()==PLAN["total"]
    assert len(scores[scores.tag.eq("main")])==len(groups)==8
    assert len(scores[scores.plotted])==len(scores)-2*len(groups)
    assert stats.expected_per_estimator.sum()==len(scores)*155
    assert scores.test_ppl.gt(1).all()
    comparison(means,RESULTS)
    for name, frame in (("summary",stats),("scores",scores),("means",means),("trends",trends)):
        frame.to_csv(RESULTS/(name+".csv"),index=False)
        shutil.copyfile(RESULTS/(name+".csv"),EXPORT/(name+".csv"))
    for dest in [RESULTS,EXPORT]:
        shutil.copyfile(ROOT/"provenance.json",dest/"provenance.json")
    shutil.copyfile("plan.json",EXPORT/"plan.json")
    with zipfile.ZipFile(EXPORT/"environments.zip","w",zipfile.ZIP_DEFLATED) as z:
        for f in sorted(ROOT.glob("environment-*.txt")):
            z.write(f,arcname=f.name)
        for f in sorted(ROOT.glob("manifest-*.sha256")):
            z.write(f,arcname=f.name)
    writeup(stats, scores, means, trends)
    subprocess.run([sys.executable,"analysis/run.py"],check=True)
    subprocess.run([sys.executable,"ladder.py"],check=True)
    assert len(list(RESULTS.glob("*/release.jpg")))==8
    assert len(list(RESULTS.rglob("*.jpg")))>=52
    assert (RESULTS/"averages/averages.pdf").is_file()
    assert len(pd.read_csv(RESULTS/"averages/model_alpha.csv"))==2*len(scores)
    manifest(RESULTS)
    with zipfile.ZipFile(EXPORT/"results.zip","w",zipfile.ZIP_DEFLATED) as z:
        for f in sorted(RESULTS.rglob("*")):
            if f.is_file():
                z.write(f,arcname=str(f))
    manifest(EXPORT)
    print("VERIFIED",len(scores),"checkpoints",len(SHARED),"matched training steps",len(list(RESULTS.rglob("*.jpg"))),"images")



if __name__ == "__main__":
    build()
