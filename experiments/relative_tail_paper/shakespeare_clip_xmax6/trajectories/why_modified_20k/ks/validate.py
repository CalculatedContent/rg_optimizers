"""Check the bootstrap implementation against WeightWatcher on original and simulated spectra."""
import argparse
from io import BytesIO
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile
import numpy as np
import pandas as pd

from ks_bootstrap import HERE, EPS, stats, sample_spectra


def compare(lib,x,k,fit_spectrum,WWFit):
    raw,_,clip=fit_spectrum(x)
    full=WWFit(x)
    alt_i=len(x)-clip['k_retained']-clip['actual_removed']
    a=raw['alpha']-clip['alpha']
    d0,d1,d2,d3=raw['D'],clip['D'],full.Ds[alt_i],full.Ds[len(x)-k]
    expected=[d0,d0*np.sqrt(raw['k_retained']),d1,d1*np.sqrt(clip['k_retained']),
              d2,d2*np.sqrt(len(x)-alt_i),a,clip['actual_removed'],raw['k_retained'],clip['k_retained'],
              d3,d2-d0]
    out=stats(lib,x,k)[0]
    np.testing.assert_allclose(out,expected,rtol=1e-8,atol=1e-9)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True,type=Path)
    p.add_argument('--adapter-dir',required=True,type=Path)
    args=p.parse_args()
    sys.path.insert(0,str(args.adapter_dir.resolve()))
    from adapter import fit_spectrum
    from weightwatcher.WW_powerlaw import WWFit
    ref=pd.read_csv(HERE/'fit_ks.csv').sort_values(['arm','step','layer','seed'])
    rng=np.random.default_rng(80073)
    studies=[]
    for _,group in ref.groupby(['arm','step']):
        for _,sub in group.groupby(group.removed>0):
            studies.extend(sub.iloc[np.linspace(0,len(sub)-1,3,dtype=int)].to_dict('records'))
    checked=0
    with tempfile.TemporaryDirectory() as tmp, ZipFile(args.source/'spectra.zip') as z:
        lib=str(Path(tmp)/'ks.so');subprocess.run(['cc','-std=c99','-shared','-fPIC','-O3',str(HERE/'ww_ks.c'),'-o',lib,'-lm'],check=True)
        for row in studies:
            with np.load(BytesIO(z.read(f"spectra/{row['arm']}_{row['seed']}_{row['step']}.npz"))) as spectra:
                e=np.sort(spectra[row['layer']]);x=e[e>EPS]
            for k,alpha in [(row['raw_k'],row['raw_alpha']),(row['intact_k'],row['intact_alpha'])]:
                k=int(k);compare(lib,x,k,fit_spectrum,WWFit); checked+=1
                for w in sample_spectra(x,k,alpha,2,rng):
                    compare(lib,w,k,fit_spectrum,WWFit);checked+=1
    print(f'{checked} original/simulated/fixed-cutoff comparisons matched the WeightWatcher 0.7.7 raw and strict-six adapter.')


if __name__=='__main__':main()
