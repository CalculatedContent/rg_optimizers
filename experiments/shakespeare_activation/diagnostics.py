"""Export occupations of the original singular modes for fitted and retained ranks."""
from pathlib import Path
import csv
import json
import sys

import numpy as np
from matrix import Book,KEYS


def run(prepared, results):
    state = dict(np.load(prepared/'state.npz'))
    book = Book(state, dict(np.load(prepared/'moments.npz')))
    ref = json.loads((results/'frozen.json').read_text())
    fits = json.loads((results/'fits.json').read_text())
    arm = ref['metadata']['optimizer']
    name = results/'occupations.csv'
    with name.open('w',newline='') as f:
        out = csv.writer(f)
        out.writerow(['optimizer','matrix','component','eigenvalue','slope_mp_k','slope_mp_alpha',
                      'fit_bound','primary_rank','independent_rank','n_tail','n_96','n_primary','n_independent'])
        for key in KEYS:
            fit=fits[key]
            u = book.bases[key]['svd']
            c = book.bases[key]['moment']
            overlap = np.square(u.T @ c)
            cumulative = np.cumsum(overlap,axis=1)
            k=fit['posterior_k']
            kp=ref['deployments']['primary']['plan'].get(key,128)
            ki=ref['independent'].get(key,128)
            ranks = np.array([k,96,kp,ki])
            occ = cumulative[:,ranks-1].clip(0,1)
            np.testing.assert_allclose(occ.sum(0),ranks,atol=1e-8,rtol=0)
            for j,lam in enumerate(book.s[key]**2):
                out.writerow([arm,key,j+1,lam,k,fit['alpha'],fit['alpha_at_bound'],kp,ki,*occ[j]])
    print(arm, len(KEYS)*128, 'modes')


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
