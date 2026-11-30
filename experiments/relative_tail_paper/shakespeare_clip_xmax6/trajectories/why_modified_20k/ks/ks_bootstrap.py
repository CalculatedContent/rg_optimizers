"""Conditional finite-sample calibration of raw and six-clipped Shakespeare KS distances."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
from ctypes import CDLL, c_int
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import tempfile
import time
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
COLUMNS=('raw_D','raw_Dsqrtk','strict_D','strict_Dsqrtk','intact_D','intact_Dsqrtk',
         'alpha_drop','removed','raw_k','strict_k','fixed_D','intact_gap')
SIM_STATS=('raw_D','raw_Dsqrtk','strict_D','strict_Dsqrtk','intact_D','intact_Dsqrtk','alpha_drop','fixed_D','intact_gap')
EPS=1e-5


@lru_cache(maxsize=1)
def load_library(path):
    lib=CDLL(path)
    data=np.ctypeslib.ndpointer(dtype=np.float64,ndim=2,flags='C_CONTIGUOUS')
    lib.statistics.argtypes=[data,c_int,c_int,c_int,data]; lib.statistics.restype=None
    return lib


def stats(path,x,k):
    x=np.ascontiguousarray(np.atleast_2d(x),dtype='float64')
    out=np.empty((len(x),len(COLUMNS)))
    load_library(path).statistics(x,x.shape[1],len(x),int(k),out)
    return out


def sample_spectra(x,k,alpha,b,rng):
    # Condition on the empirically selected threshold observation and counts.
    # The measured body and the one observed tail minimum stay fixed.
    threshold=x[-k]
    draws=np.sort(threshold*(1+rng.pareto(alpha-1,size=(b,k-1))),axis=1)
    return np.column_stack((np.broadcast_to(x[:len(x)-k+1],(b,len(x)-k+1)),draws))


def calibrate(job):
    index,replicates,master,lib,label,x,raw,strict=job
    x=np.sort(np.asarray(x,dtype='float64'))
    x=x[x>EPS]
    raw_k=int(raw.k_retained)
    intact_k=int(strict.k_retained+strict.actual_removed)
    obs=stats(lib,x,raw_k)[0]
    alt=np.log(x[-intact_k:]/x[-intact_k])
    intact_alpha=1+intact_k/alt.sum()
    assert np.isclose(raw.xmin,x[-raw_k],rtol=2e-10)
    assert np.isclose(strict.xmin,x[-intact_k],rtol=2e-10)
    np.testing.assert_allclose(obs[[0,2,6,7,8,9]], [raw.D,strict.D,raw.alpha-strict.alpha,strict.actual_removed,raw.k_retained,strict.k_retained],rtol=1e-8,atol=1e-9)
    result=dict(arm=label[0],step=label[1],seed=label[2],layer=label[3],N=int(raw.N),Neligible=len(x),
                raw_alpha=raw.alpha,strict_alpha=strict.alpha,intact_alpha=intact_alpha,
                raw_xmin=raw.xmin,strict_xmin=strict.xmin,intact_k=intact_k,**dict(zip(COLUMNS,obs)))
    result.pop('fixed_D')
    result['intact_gap_ratio']=obs[4]/obs[0]
    previous=None
    for tag,k,a in [('raw_null',raw_k,raw.alpha),('intact_null',intact_k,intact_alpha)]:
        if tag=='intact_null' and raw_k==intact_k:
            boot=previous
        else:
            # Re-use the same deterministic stream for each of the two models,
            # but each matrix-seed-step has its own random stream.
            rng=np.random.default_rng(np.random.SeedSequence([master,index,k]))
            boot=stats(lib,sample_spectra(x,k,a,replicates,rng),k)
            if tag=='raw_null': previous=boot
        sim_fixed=obs[0] if tag=='raw_null' else obs[4]
        for name in SIM_STATS:
            col=COLUMNS.index(name)
            target=sim_fixed if name=='fixed_D' else obs[col]
            dist=boot[:,col]
            result[f'{tag}_{name}_mc']=(1+np.sum(dist>=target-1e-11))/(1+replicates)
            result[f'{tag}_{name}_median']=np.median(dist)
        result[f'{tag}_clip_rate']=np.mean(boot[:,COLUMNS.index('removed')]>0)
    return result


def summarize(df):
    out=[]
    for (arm,step),data in df.groupby(['arm','step']):
        for subset,g in [('all',data),('changed',data[data.removed>0]),('unchanged',data[data.removed==0])]:
            s=dict(arm=arm,step=step,subset=subset,n=len(g))
            for name in ('raw_D','strict_D','intact_D','raw_Dsqrtk','strict_Dsqrtk','intact_Dsqrtk','raw_k','strict_k',
                         'intact_k','intact_gap','raw_null_raw_D_mc','intact_null_fixed_D_mc','intact_null_intact_D_mc'):
                s[name+'_median']=g[name].median()
            for label,mask in [('strict_D_up',g.strict_D>g.raw_D+1e-10),('strict_Z_up',g.strict_Dsqrtk>g.raw_Dsqrtk+1e-10),
                               ('intact_gap_le_01',g.intact_gap<=.01000000001),('raw_null_selected_raw_D_le05',g.raw_null_raw_D_mc<=.05),
                               ('raw_null_selected_strict_D_le05',g.raw_null_strict_D_mc<=.05),
                               ('intact_null_selected_intact_D_le05',g.intact_null_intact_D_mc<=.05),
                               ('intact_null_fixed_D_le05',g.intact_null_fixed_D_mc<=.05),
                               ('raw_null_fixed_D_le05',g.raw_null_fixed_D_mc<=.05)]:
                s[label]=int(mask.sum())
            out.append(s)
    return pd.DataFrame(out)


def save_layer_summary(data,path):
    bylayer=data.assign(changed=data.removed>0, raw_large=data.raw_null_raw_D_mc<=.05,
                        intact_large_reselected=data.intact_null_intact_D_mc<=.05,
                        intact_large_fixed=data.intact_null_fixed_D_mc<=.05)
    factors=bylayer.groupby(['arm','step','layer'],sort=True)
    layers=factors.agg(n=('seed','size'), clips=('changed','sum'), raw_D_median=('raw_D','median'),
        strict_D_median=('strict_D','median'), restored_D_median=('intact_D','median'),
        raw_k_median=('raw_k','median'), strict_k_median=('strict_k','median'),
        median_restored_gap=('intact_gap','median'),raw_large=('raw_large','sum'),
        intact_large_reselected=('intact_large_reselected','sum'),intact_large_fixed=('intact_large_fixed','sum'))
    layers.to_csv(path/'layer_ks.csv',float_format='%.8g')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,required=True,help='trajectory folder with spectra.zip and layer_fits.csv')
    ap.add_argument('--reps',type=int,default=9999); ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--out',type=Path,default=HERE); args=ap.parse_args()
    if args.reps<99: raise ValueError('Use at least 99 resamples')
    start=time.monotonic()
    args.out.mkdir(parents=True,exist_ok=True); ref=pd.read_csv(args.source/'layer_fits.csv')
    ref=ref[(ref.step==20000)|((ref.arm=='sgdm')&(ref.step==33000))]
    ref=ref.set_index(['arm','step','seed','layer','mode']).sort_index()
    with tempfile.TemporaryDirectory() as tmp:
        lib=str(Path(tmp)/'ks.so')
        subprocess.run(['cc','-O3','-std=c99','-shared','-fPIC',str(HERE/'ww_ks.c'),'-o',lib,'-lm'],check=True)
        jobs=[]
        with ZipFile(args.source/'spectra.zip') as archive:
            for arm,step,seed in sorted(set(x[:3] for x in ref.index)):
                with np.load(BytesIO(archive.read(f'spectra/{arm}_{seed}_{step}.npz')),allow_pickle=False) as pack:
                    for layer in sorted(pack.files):
                        label=(arm,step,seed,layer)
                        jobs.append((len(jobs),args.reps,92713,lib,label,pack[layer],ref.loc[label+('off',)],ref.loc[label+('strict_six',)]))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results=list(pool.map(calibrate,jobs,chunksize=2))
    data=pd.DataFrame(results)
    assert len(data)==360 and (data[['raw_D','strict_D','intact_D']]>=0).all().all()
    assert (data.intact_gap>=-1e-10).all()
    stable=data[data.removed==0]
    np.testing.assert_allclose(stable.raw_null_raw_D_mc,stable.intact_null_raw_D_mc)
    data.to_csv(args.out/'fit_ks.csv',index=False,float_format='%.10g')
    summarize(data).to_csv(args.out/'group_ks.csv',index=False,float_format='%.8g')
    save_layer_summary(data,args.out)
    meta={'reps_per_distinct_null':args.reps,'matrix_seed_checkpoints':len(data),'distinct_nulls':len(data)+int((data.intact_k!=data.raw_k).sum()),
          'master_seed':92713,'runtime_seconds':round(time.monotonic()-start,2),'sha256_inputs':{n:sha256((args.source/n).read_bytes()).hexdigest() for n in ['spectra.zip','layer_fits.csv']}}
    (args.out/'run.json').write_text(json.dumps(meta,indent=2)+'\n'); print(meta)


if __name__=='__main__': main()
