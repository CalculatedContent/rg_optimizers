"""Compare public API tables with the original fits. No model fitting occurs here."""
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median
import sys

import numpy as np

here = Path(__file__).resolve().parent
root = here.parent
results = Path(sys.argv[1]) if len(sys.argv)>1 else here / "out"
sample = json.loads((here / "sample.json").read_text())

def get_rows(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))

def get_native(p):
    rows = get_rows(p)
    mapping = {int(r["layer_id"]): r for r in rows}
    assert len(rows) == len(mapping)
    return mapping

def compare(group):
    folder,blocks,roles = sample[group]
    src = root / folder / "shards" / group
    dst = results / group
    select = json.loads((dst / "selection.json").read_text())
    archived = {r["matrix"].removesuffix(".weight"):r for r in get_rows(src/"fits.csv")
                if r['role'] in list(roles) and r['matrix'].endswith('.weight')
                and int(re.search(r"\.(\d+)\.",r["matrix"])[1]) in blocks}
    module = {int(i):name for i,name in select["selection"].items()}
    assert set(module.values()) == set(archived) and len(module) == len(archived)
    assert select["weightwatcher"] == "8a82ea0e8c9e46c3f347499b74e16080ef19e474"
    info = json.loads((root / folder / "models.lock.json").read_text())[group.rsplit('-',1)[0]]
    assert info["sha256"][select["file"]] == select["sha256"]
    native = {}
    for pkg in ['ww','sharp_mp']:
        print(group,pkg,'byte-identical repeats:', (dst/f'{pkg}_1.csv').read_bytes() == (dst/f'{pkg}_2.csv').read_bytes())
        for run in [1,2]:
            native[pkg,run] = get_native(dst / f"{pkg}_{run}.csv")
            assert native[pkg,run].keys() == module.keys()
    with np.load(src/"spectra.npz",allow_pickle=False) as spec, np.load(dst/"esds.npz",allow_pickle=False) as esds:
        for layer_id, name in module.items():
            a = archived[name]
            assert all(a[f] == select[f] for f in ['file','revision','repo'])
            old = spec[a["spectrum"]]
            assert sha256(old.tobytes()).hexdigest() == a["spectrum_sha256"]
            x = esds[a["spectrum"]]
            assert old.shape == x.shape and np.all(np.isfinite(x))
            err = float(np.max(np.abs(x-old))/old[-1])
            y = x[x>max(x[-1],1.e-300)*1.e-12]
            assert all([int(d[layer_id]["M"]),int(d[layer_id]["N"])]==sorted([int(a["rows"]),int(a["cols"])]) for d in native.values())
            assert all(name in {d[layer_id][k].removesuffix('.weight') for k in ('name','longname') if k in d[layer_id]} for d in native.values())
            s,w = [native[p,1][layer_id] for p in ("sharp_mp","ww")]
            fits = s["status"]=="success" and w["status"]=="success"
            u = h = None
            if s["status"]=="success":
                assert float(s["xmin"]) == float(s["sharp_mp_tail_onset"])
                assert int(s["num_pl_spikes"]) == int(float(s["sharp_mp_posterior_k"]))
                u = float(max(float(s['xmin']),float(s['sharp_mp_bulk_mean'])*(1+np.sqrt(float(s['sharp_mp_q'])))**2))
                h = int(np.count_nonzero(y>=u))
            paired = fits and int(s["num_pl_spikes"]) >= 1 and h >= 10
            for pkg,prefix,title in [('ww','ww','WWFit'),('sharp_mp','slope','Slope MP')]:
                r,b = [native[pkg,run][layer_id] for run in (1,2)]
                ok0 = a[prefix+'_status']=='ok'
                ok1 = r['status']=='success'
                both = ok0 and ok1
                first = float(a[prefix+'_alpha']) if ok0 else None
                second = float(r["alpha"]) if ok1 else None
                diff = abs(first-second) if both else None
                if both: assert math.isfinite(diff) and first>1 and second>1
                left = float(a['ww_cutoff' if pkg=='ww' else 'slope_onset']) if ok0 else None
                right = float(r['xmin']) if ok1 else None
                k0 = int(a[prefix+'_k']) if ok0 else None
                k1 = int(r['num_pl_spikes']) if ok1 else None
                d0 = float(a['ww_ks' if pkg=='ww' else 'slope_tail_ks']) if ok0 and a['ww_ks' if pkg=='ww' else 'slope_tail_ks'] else None
                d1 = float(r['D']) if ok1 else None
                fields = ['alpha','xmin','num_pl_spikes','D','status','lambda_max']
                fields += [k for k in r if k.startswith('sharp_mp_')]
                yield dict(model=a['key'], matrix=a['matrix'], role=a['role'], estimator=title,
                    archive_alpha=first, analyze_alpha=second, abs_delta=diff,
                    alpha_exact=(first.hex()==second.hex()) if both else None,
                    same_3dp=(f"{first:.3f}"==f"{second:.3f}") if both else None,
                    archive_status=a[prefix+'_status'], analyze_status=r['status'],
                    analyze_error=r.get("sharp_mp_error",""), archive_paired=a["paired"], analyze_paired=paired,
                    analyze_alpha_repeat=float(b["alpha"]) if b["status"]=="success" else None,
                    repeat_same=all(r.get(k)==b.get(k) for k in fields),
                    archive_k=k0, analyze_k=k1, archive_xmin=left, analyze_xmin=right,
                    archive_ks=d0, analyze_ks=d1,
                    archive_u=float(a["slope_cutoff"]) if pkg=='sharp_mp' and ok0 else None,
                    analyze_u=u if pkg=='sharp_mp' else None,
                    archive_h=int(a["slope_h"]) if pkg=='sharp_mp' and ok0 else None,
                    analyze_h=h if pkg=='sharp_mp' else None,
                    esd_max_error_over_lambda_max=err, esd_exact=np.array_equal(old,x),
                    archive_input_n=int(a['numerical_rank']),
                    analyze_input_n=int(np.count_nonzero(x>1.e-5)) if pkg=='ww' else len(y),
                    shard_layer_id=layer_id, rows=a['rows'],cols=a['cols'], repo=a["repo"],
                    revision=a['revision'],file=a['file'],spectrum=a['spectrum'])

def report(rows):
    for method in ('WWFit','Slope MP'):
        allrows = [r for r in rows if r['estimator']==method]
        good = [r for r in allrows if r["abs_delta"] is not None]
        print(method,len(allrows),'comparable',len(good),'exact',sum(r['alpha_exact'] for r in good),'same 3 decimals',sum(r['same_3dp'] for r in good))
        print('median/max',median(r['abs_delta'] for r in good),max(r['abs_delta'] for r in good))
        print('k matching',sum(r['archive_k']==r['analyze_k'] for r in good))
        if method=='Slope MP':
            print('h matching',sum(r['archive_h']==r['analyze_h'] for r in good))
        for r in sorted(good,key=lambda r:-r['abs_delta'])[:5]:
            print(r['model'],r['matrix'],r['archive_alpha'],r['analyze_alpha'],r['archive_k'],r['analyze_k'])
        for r in allrows:
            if not r["repeat_same"] or r['abs_delta'] is None or str(r["analyze_paired"])!=r["archive_paired"]:
                print('Check',r['model'],r['matrix'],r['archive_status'],r['analyze_status'],r['archive_paired'],r['analyze_paired'],r['repeat_same'])
    print('max relative spectral discrepancy',max(r['esd_max_error_over_lambda_max'] for r in rows))

if __name__ == '__main__':
    rows=[r for group in (sys.argv[2:] or sample) for r in compare(group)]
    report(rows)
    with (results/"comparison.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
