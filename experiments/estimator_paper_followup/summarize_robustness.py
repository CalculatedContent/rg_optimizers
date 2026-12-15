"""Paired analysis of the frozen 2,400-spectrum follow-up experiment."""
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile
import argparse
import pandas as pd

METHODS = ['MLE_KS10', 'WW_original', 'Slope_MP', 'Silverstein']
KEYS = ['model', 'case', 'matrix_id', 'm', 'Q', 'generator_alpha']


def report(path, out):
    out.mkdir(exist_ok=True, parents=True)
    print("Archive SHA256", sha256(path.read_bytes()).hexdigest())
    with ZipFile(path) as z, z.open('fits.jsonl') as f:
        d = pd.read_json(f, lines=True)
    assert set(d.method) == set(METHODS)
    assert len(d) == 9600 and d.matrix_id.nunique() == 2400
    assert not d.duplicated(['matrix_id', 'method']).any()
    assert d.groupby('matrix_id').spectrum_sha256.nunique().eq(1).all()
    d.groupby(['method','model','case','status']).size().rename('count').to_csv(out/'coverage.csv')
    rows = []
    for name in ['generator_abs_deviation','heldout_full_ks','heldout_logsurvival_rmse']:
        p = d[d.status.eq('ok')].pivot(index=KEYS,columns='method',values=name)
        for method in ['Slope_MP','Silverstein']:
            for ref in ['WW_original','MLE_KS10']:
                pairs = p[[method,ref]].dropna()
                for (model,case),x in pairs.groupby(level=['model','case']):
                    delta=x[method]-x[ref]
                    rows.append(dict(model=model,case=case,metric=name,method=method,
                                     reference=ref,n=len(x),mean=x[method].mean(),
                                     reference_mean=x[ref].mean(),mean_difference=delta.mean(),
                                     fraction_smaller=delta.lt(0).mean()))
    pd.DataFrame(rows).to_csv(out/'robustness_paired.csv',index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    report(args.archive,args.out)
