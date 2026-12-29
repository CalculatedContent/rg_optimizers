"""Independent, single-process scalar audit of the dyadic AD rankings.

From the experiment root after generating bank/: python dyadic/check.py.
Needs NumPy and a C99 compiler named cc. No search code or result file is read.
Each row describes a distinct shape after selecting its best of 55 scales.
"""
from pathlib import Path
import csv
import ctypes
import itertools
import json
import os
import subprocess
import tempfile

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ALPHAS = [1.1, 1.15, 1.25, 1.4, 1.5, 1.65, 1.8, 1.9, 2., 2.1, 2.25,
          2.5, 2.75, 3., 3.5, 4., 4.5, 5., 5.5, 6., 6.5]
COUNTS = [1, 2, 3, 4, 6, 8, 10, 13, 16, 20, 24, 27, 32, 40, 48, 64, 80, 96, 112, 122, 127]
RATIOS = [1., 1.05, 1.2, 1.5, 2., 3., 4., 6., 10., 20.]
SHAPES = list(itertools.product(ALPHAS, COUNTS, RATIOS))
SHAPES.extend(itertools.product([0.], COUNTS, RATIOS[1:]))
SHAPES.append((-1., 0, 1.))
OFFSETS = sorted({sign * x / 200. for sign in (-1, 1)
                  for x in [*range(21), 24, 30, 40, 60, 100, 160, 320]})
WINDOWS = (2, 4, 8, 16, 32, 64)
assert len(SHAPES) == 4600 and len(OFFSETS) == 55

# Express AD in forward rank order, with separate weights for log CDF and
# log survival. The conditional threshold is the observation BEFORE the
# upper h observations. All 128 eigenvalues in each input are distinct.
SOURCE = r"""
#include <math.h>
static double ad(const double *p, int h) {
    double base = h==128 ? 0. : p[127-h];
    if (1.-base <= 1.e-12) return INFINITY;
    double acc = 0.;
    for (int i=0; i<h; ++i) {
        double q = (p[128-h+i] - base) / (1.-base);
        if (q < 1.e-12) q = 1.e-12;
        if (q > 1.-1.e-12) q = 1.-1.e-12;
        acc -= (2*i+1)*log(q) + (2*(h-i)-1)*log1p(-q);
    }
    return acc/(h*h)-1.;
}
void audit(const double *p, double *out) {
    for (int m=0; m<8; ++m) {
        for (int j=0; j<55; ++j) {
            out[0] = ad(p,128);
            int a = 1;
            for (int h=2; h<=64; h*=2) out[a++] = ad(p,h);
            out += 7;
            p += 128;
        }
    }
}
"""

def audit():
    raw = json.loads((ROOT / 'spectra.json').read_text())
    names = sorted(raw)
    data = np.array([raw[name] for name in names], dtype='float64')
    assert data.shape == (8,128) and np.all(np.diff(data,axis=1)>0) and data.min()>0
    medians = (data[:,63]+data[:,64])/2
    scaled = np.empty((8,4600,55), dtype='float64')
    scores = np.empty((8,4600,55,7), dtype='float64')
    buf = np.empty((8,55,7), dtype='float64')
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / 'audit.so'
        subprocess.run(['cc', '-std=c99', '-O3', '-ffp-contract=off', '-shared',
                        '-fPIC', '-x', 'c', '-', '-o', str(lib), '-lm'],
                       input=SOURCE, text=True, check=True)
        evaluate = ctypes.CDLL(str(lib)).audit
        double_array = np.ctypeslib.ndpointer(dtype='float64', ndim=3, flags='C_CONTIGUOUS')
        evaluate.argtypes = (double_array,double_array)
        evaluate.restype = None
        offsets = np.exp(OFFSETS)
        for i in range(4600):
            x, f = np.load(ROOT / 'bank' / f'{i}.npy',allow_pickle=False)
            assert np.isfinite(f).all() and np.all(np.diff(f)>=0) and np.all(np.diff(x)>=0)
            scales = (medians / np.interp(.5, f, x))[:,None] * offsets
            scaled[:,i,:] = scales
            p = np.interp(data[:,None,:] / scales[:,:,None], x, f, left=0., right=1.)
            evaluate(p,buf)
            scores[:,i,:,:] = buf
    assert not np.isnan(scores).any()
    totals = scores[:,:,:,0] + scores[:,:,:,1:].mean(axis=-1)
    rows=[]
    params = np.array(SHAPES)
    for m,name in enumerate(names):
        loss = totals[m].min(axis=1)
        rank = np.argsort(loss,kind='stable')
        for family,mask in [('Pareto',params[:,0]>1), ('two_atom',params[:,0]==0), ('MP',params[:,0]<0)]:
            order = rank[mask[rank]]
            winner = loss[order[0]]
            if not np.isfinite(winner):
                # Every scale has zero numerical survival at a window boundary.
                rows.append(dict(matrix=name, family=family, jointAD='inf', near_shapes=0,
                                 eligible_candidates=0, all_candidates=int(mask.sum())*55))
                print(name, family, 'no valid candidate', flush=True)
                continue
            near = params[order[loss[order]<=winner*1.05]]
            for family_rank,i in enumerate(order[:3],1):
                j = totals[m,i].argmin()
                a,k,r=SHAPES[i]
                s = scaled[m,i,j]
                parts = scores[m,i,j]
                row = dict(matrix=name, family=family, family_rank=family_rank,
                           overall_shape_rank=1+int(np.flatnonzero(rank==i)[0]),
                           shape_id=i, scale_id=j, alpha=a if a>1 else '', k=k,
                           ratio=r, scale=s, offset=OFFSETS[j], jointAD=loss[i],
                           full_ad=parts[0], mean_tail_ad=parts[1:].mean(),
                           **{f'ad{h}':v for h,v in zip(WINDOWS,parts[1:])},
                           near_shapes=len(near), a_min=near[:,0].min() if a>1 else '',
                           a_max=near[:,0].max() if a>1 else '',
                           k_min=int(near[:,1].min()), k_max=int(near[:,1].max()),
                           eligible_candidates=int(np.isfinite(totals[m,mask]).sum()),
                           all_candidates=int(mask.sum())*55)
                rows.append(row)
                if family_rank==1:
                    print(name,family,i,j,a,k,r,loss[i],len(near),flush=True)
    assert len({(r['matrix'],r['family']) for r in rows}) == 24
    with (HERE/'check.csv').open('w', newline='') as file:
        writer=csv.DictWriter(file,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

if __name__=='__main__':
    audit()
