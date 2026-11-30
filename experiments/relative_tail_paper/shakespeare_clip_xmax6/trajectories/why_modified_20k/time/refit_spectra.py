"""Recompute both spectral fits from every saved full spectrum and rebuild the comparison."""
import argparse
import io
from pathlib import Path
import re
import shutil
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from adapter import fit_spectrum

HERE=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=HERE)
    p.add_argument('--out',type=Path,default=Path('refit'))
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    original=pd.read_csv(a.input/'nearby_layer_fits.csv.gz').set_index(['seed','step','layer','mode'])
    rows=[]
    with ZipFile(a.input/'nearby_spectra.zip') as z:
        for name in sorted(z.namelist()):
            m=re.fullmatch(r'modified_(\d+)_(\d+)\.npz',name)
            if not m:raise ValueError(name)
            seed,step=map(int,m.groups())
            with np.load(io.BytesIO(z.read(name)),allow_pickle=False) as pack:
                assert len(pack.files)==18
                for layer in pack.files:
                    off,_,strict=fit_spectrum(pack[layer])
                    for fit in [off,strict]:
                        ref=original.loc[(seed,step,layer,fit['mode'])]
                        assert fit['k_retained']==ref.k_retained and fit['actual_removed']==ref.actual_removed
                        np.testing.assert_allclose([fit['alpha'],fit['D']],[ref.alpha,ref.D],rtol=2e-8,atol=5e-10)
                        rows.append(dict(arm='modified',seed=seed,step=step,layer=layer,origin=ref.origin,
                            archived_alpha=ref.archived_alpha,archived_D=ref.archived_D,archived_k=ref.archived_k,archived_N=ref.archived_N,
                            delta_untrimmed_alpha=off['alpha']-ref.archived_alpha,delta_untrimmed_D=off['D']-ref.archived_D,**fit))
    assert len(rows)==len(original)
    pd.DataFrame(rows).to_csv(a.out/'nearby_layer_fits.csv.gz',index=False,float_format='%.12g')
    for n in ['nearby_evaluations.csv','archived_comparison.csv','validation_selected.csv']:
        if (a.input/n).resolve()!=(a.out/n).resolve():shutil.copy(a.input/n,a.out/n)
    subprocess.run([sys.executable,str(HERE/'summarize.py'),'--input',str(a.out),'--out',str(a.out)],check=True)


if __name__=='__main__':main()
