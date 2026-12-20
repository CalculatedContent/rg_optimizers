"""Match exact layer paths across the two OpenRaiser recipes within architecture."""
import csv
from pathlib import Path
import sys
from statistics import mean, median


def compare(root):
    with (root / 'matrices.csv').open() as f:
        rows = list(csv.DictReader(f))
    result = []
    for arch in ('transformer', 'gla'):
        for role in ('K', 'Q'):
            arms = {opt: {r['matrix']: r for r in rows
                          if r['key'] == arch+'-'+opt and r['role']==role}
                    for opt in ('muon', 'adamw')}
            assert set(arms['muon']) == set(arms['adamw']) and len(arms['muon']) == 24
            names = [k for k in arms['muon'] if all(d[k]['paired']=='True' for d in arms.values())]
            for name in names:
                assert len({(d[name]['rows'], d[name]['cols']) for d in arms.values()}) == 1
            for opt, mats in arms.items():
                pool = [mats[k] for k in names]
                r = dict(architecture=arch, role=role, optimizer=opt,
                         total=len(mats), eligible=len(pool))
                r['ww_alpha_mean'] = mean(float(x['ww_alpha']) for x in pool)
                r['slope_alpha_mean'] = mean(float(x['slope_alpha']) for x in pool)
                r['bulk_d_median'] = median(float(x['bulk_d']) for x in pool)
                r['fitted_overlap'] = sum(x['slope_overlap']=='True' for x in pool)
                scored = [x for x in pool if x['ww_common_log_rmse'] and x['slope_common_log_rmse']]
                r['scored'] = len(scored)
                r['lower_slope_log_rmse'] = sum(float(x['slope_common_log_rmse']) <
                                                  float(x['ww_common_log_rmse']) for x in scored)
                result.append(r)
    with (root / 'matched.csv').open('w', newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(result[0]))
        w.writeheader()
        w.writerows(result)


if __name__ == '__main__':
    compare(Path(sys.argv[1]))
