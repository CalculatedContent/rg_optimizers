import pandas as pd,numpy as np,json
from pathlib import Path
out=Path("report");out.mkdir(exist_ok=True)
data={}
parts=sorted(Path("parts").glob("precision-*"))
assert parts
for name in ("fits","crossover","trap_runs","traps"):
    records=[]
    for p in parts:
        f=p/(name+".jsonl")
        if f.exists():
            assert (p/"ww_sha.txt").read_text().strip()=="a1672e7d831eb473f03b016faa554cee8cbd3a55"
            for line in f.open():
                row=json.loads(line);row["shard"]=p.name;records.append(row)
    if records:
        d=pd.DataFrame(records);d.to_csv(out/(name+".csv"),index=False);data[name]=d
f=data["fits"]
assert not f.duplicated(["shard","case","method"]).any()
f["aspect_group"]=pd.cut(f.aspect,[0,.25,.5,.9,1],labels=["<=.25",".25-.5",".5-.9",".9-1"])
f["alpha_below2"]=f.alpha.lt(2).where(f.alpha.notna())
f["abs_rank_delta"]=abs(f.rank_alpha-f.alpha)
f.groupby(["group","aspect_group","method","status"],observed=True).size().to_csv(out/"coverage.csv")
ok=f[f.status=="ok"]
ok.groupby(["group","aspect_group","method","alpha_below2"],observed=True)[["alpha","rank_alpha","rank_rmse","rank_beta_iqr","tested_k","k","old_gap","gap","energy_effective_rank","abs_rank_delta"]].agg(["count","median"]).to_csv(out/"stratified.csv")
print(f.groupby(["group","method","status"]).size().to_string())
if "trap_runs" in data:
    t=data["trap_runs"];print(t.groupby(["status"]).size())
    t.groupby(["shard","status"]).size().to_csv(out/"trap_coverage.csv")
print("Shards with results",len(parts),"expected",37)
assert len(parts)==37
counts=f.groupby("group").size()/3
assert counts["SETOL"]==90 and counts["FashionMNIST"]==720 and counts["Modern29M"]==24
assert counts["JEPA-1k"]==64 and counts["JEPA-22k"]==64
assert sum(counts[g] for g in counts.index if g.startswith(("AdamW","SGDM","Muon")))==240
