"""Extract the three original fits and three bandwidths for each archived crossover case.
The archive is GitHub Actions artifact 17184974868, run 50200473872.
"""
import argparse,csv,hashlib,io,zipfile,collections
from pathlib import Path
D=Path(__file__).resolve().parent
PIN='607837e2b4dec8e2fac7644676d6b4fbccb415349e3c7b87b43c6752764bfb94'
METHODS=('MLE','Slope-MP','Silverstein')
CASE=('case shard group role m n seed step stage epoch block resolved digest atlas_digest '
      'checkpoint_sha256 energy_effective_rank stable_rank').split()
FIELDS=('case status alpha cut onset k tested_k at_bound rank_alpha rank_rmse old_gap gap '
        'init_raw alpha_spread left_low_selected left_low_count right_low_selected right_low_count').split()
def save(name,rows):
    with (D/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)
    if (D/name).stat().st_size>430000:raise ValueError(name)
def read(name):
    with (D/name).open() as f:return list(csv.DictReader(f))
def extract(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=PIN:raise ValueError('unexpected precision-summary SHA-256')
    with zipfile.ZipFile(path) as z:
        fit=list(csv.DictReader(io.TextIOWrapper(z.open('fits.csv'))))
        cross=list(csv.DictReader(io.TextIOWrapper(z.open('crossover.csv'))))
    assert len(fit)==4086 and len(cross)==3180
    cases={}; fits=collections.defaultdict(dict)
    for row in fit:
        k=row['case']; m=row['method']
        assert k not in fits[m] and m in METHODS
        item={f:row[f] for f in CASE}
        assert item==cases.setdefault(k,item)
        fits[m][k]={f:row[f] for f in FIELDS}
    assert len(cases)==len({r['digest'] for r in cases.values()})==1362
    save('cases.csv',[cases[k] for k in sorted(cases)])
    for method in METHODS:
        assert fits[method].keys()==cases.keys()
        save('fit_'+method+'.csv',[fits[method][k] for k in sorted(cases)])
    ranks=[]
    for row in cross:
        k=row['case']
        assert all(cases[k][f]==row[f] for f in ('digest','shard'))
        ranks.append({f:row[f] for f in ('case','bandwidth','pdf_cross_rank','ccdf_cross_rank','integrated_ccdf_cross_rank')})
    assert len({(r['case'],r['bandwidth']) for r in ranks})==len(ranks)
    save('curvature.csv',sorted(ranks,key=lambda r:(r['case'],r['bandwidth'])))
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('archive',type=Path)
    extract(ap.parse_args().archive)
