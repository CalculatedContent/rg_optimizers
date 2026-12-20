"""Supplementary fixed-spectrum controls. Primary estimates come from run_check.py."""
import csv
from pathlib import Path
import numpy as np
import weightwatcher as ww
from compare import sample, root, results, get_rows

watcher = ww.WeightWatcher()
controls = []
for group,(folder,_,_) in sample.items():
    src = root / folder / "shards" / group
    data = {r["spectrum"]:r for r in get_rows(src/"fits.csv")}
    with np.load(src/"spectra.npz", allow_pickle=False) as old, np.load(results/group/"esds.npz",allow_pickle=False) as new:
        for key in new.files:
            row = data[key]
            shape = (int(row["rows"]),int(row["cols"]))
            for source,x in [("Gram",old[key]),("SVD",new[key])]:
                for pkg,rule in [("ww","relative"),("ww","default"),("sharp_mp","default")]:
                    options = {"thresh":max(x[-1],1e-300)*1.e-12} if rule=="relative" else {}
                    aux = {}
                    r = watcher.fit_powerlaw(evals=x.copy(), matrix_shape=shape, pl_package=pkg,
                                             sharp_mp_details=aux, plot=False, **options)
                    valid = r[9] == "success"
                    controls.append(dict(model=row["key"], matrix=row["matrix"], spectrum=source,
                        package=pkg, floor=rule, status=r[9],
                        alpha=r[0] if valid else None, xmin=r[2] if valid else None,
                        k=r[6] if valid else None, D=r[4] if valid else None,
                        candidate=aux.get("sharp_mp_candidate_alpha"), error=aux.get("sharp_mp_error")))
    print("Completed",group,len(controls))
with Path("controls.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=controls[0].keys(),lineterminator="\n")
    w.writeheader()
    w.writerows(controls)
