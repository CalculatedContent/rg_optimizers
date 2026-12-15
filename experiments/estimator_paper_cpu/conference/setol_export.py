"""Run original functional sweep and export spectra/rank labels for independent ERG."""
import argparse,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import functional
from run import write,save_csv
def main():
    p=argparse.ArgumentParser();p.add_argument("--inputs",type=Path,required=True);p.add_argument("--evaluation",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--cohort",required=True);a=p.parse_args()
    a.seeds=5
    paths=sorted(a.inputs.rglob("final.npz"));assert len(paths)==5,paths
    functional.run(a)
    minima={}
    for line in (a.out/"interventions.jsonl").read_text().splitlines():
        r=json.loads(line)
        if r["method"]=="functional_min":minima[(r["checkpoint"],r["layer"])]=r
    for path in paths:
        checkpoint=str(path.relative_to(a.inputs));seed=int(path.parent.name.rsplit("_",1)[-1])
        with np.load(path,allow_pickle=False) as z:
            for j in (0,2):
                layer=f"FC{j//2+1}";w=z[f"{j}.weight"];x=np.linalg.svd(w.astype(float),compute_uv=False)**2
                r=minima[(checkpoint,layer)]
                write(a.out/"erg_calibration.jsonl",dict(cohort=a.cohort,checkpoint=checkpoint,layer=layer,seed=seed,lambda_desc=x,minimum=r["functional_min_rank"],stable=r["functional_stable_rank"]))
    save_csv(a.out/"erg_calibration.jsonl")
if __name__=="__main__":main()
