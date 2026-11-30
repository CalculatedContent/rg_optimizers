"""Apply reproducible small perturbations to real spectra and refit using the official WW backend."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import io
from importlib.metadata import version
import logging
import os
from pathlib import Path
from zipfile import ZipFile

for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
import numpy as np
import pandas as pd
from weightwatcher.RMT_Util import fit_clipped_powerlaw
from weightwatcher.WW_powerlaw import WWFit
from weightwatcher.constants import EVALS_THRESH, DEFAULT_FINGER_THRESH, WW_POWERLAW_PACKAGE

HERE=Path(__file__).resolve().parent
AMPS=(-.01,-.005,-.001,.001,.005,.01)
SECTIONS=('top_six','bottom_six')
CASES=[('baseline',0),('scale',.01)]+[(s,a) for s in SECTIONS for a in AMPS]


def perturb(spec,region,amplitude):
    if region=='baseline':
        return spec
    if region=='scale':
        return spec*(1+amplitude)
    start=int(np.searchsorted(spec,EVALS_THRESH,side='right'))
    if region=='top_six':
        take=slice(len(spec)-6,len(spec));anchor=spec[-7];end=spec[-1]
    else:
        take=slice(start,start+6);anchor=spec[start+6];end=spec[start]
    # Log displacement is maximum at the extreme and zero at the rank-seven anchor.
    power=1+np.log1p(amplitude)/np.log(end/anchor)
    assert power>0
    result=spec.copy()
    result[take]=anchor*(spec[take]/anchor)**power
    assert np.all(np.diff(result)>=0) and np.array_equal(result>EVALS_THRESH,spec>EVALS_THRESH)
    assert np.allclose(np.max(np.abs(np.log(result[take]/spec[take]))),abs(np.log1p(amplitude)))
    return result


def measure(spec):
    eligible=spec[spec>EVALS_THRESH]
    fit,reported,raw=fit_clipped_powerlaw(eligible,max_fingers=7,min_alpha=2.,
            finger_thresh=DEFAULT_FINGER_THRESH,logger=logging.getLogger('weightwatcher'),
            plot=False,pl_package=WW_POWERLAW_PACKAGE)
    r=len(eligible)-fit.N
    assert r==(reported+1 if reported else 0) and 0<=r<=6
    return dict(N=len(spec),eligible=len(eligible),removed=r,raw_k=len(raw.data),raw_alpha=raw.alpha,
                raw_D=raw.D,strict_k=len(fit.data),strict_alpha=fit.alpha,strict_D=fit.D,
                strict_full_k=len(fit.data)+r)


def trace(spec):
    e=spec[spec>EVALS_THRESH]
    raw=WWFit(e);rows=[]
    for r in range(2,7):
        f=WWFit(e[:-r]);drop=raw.alpha-f.alpha
        action='accept' if drop>DEFAULT_FINGER_THRESH else 'stop' if f.alpha<=2.0 else 'continue'
        rows.append(dict(r=r,k=len(f.data),delta_to_one=drop-1.,alpha_to_two=f.alpha-2.,action=action))
        if action!='continue':
            break
    return rows


def first_divergence(base,other):
    for l,h in zip(base,other):
        if l['action']!=h['action']:
            return dict(first_different_r=l['r'],base_action=l['action'],new_action=h['action'],
                        original_candidate_k=l['k'],new_candidate_k=h['k'],
                        original_margin_over_one=l['delta_to_one'],new_margin_over_one=h['delta_to_one'],
                        original_margin_over_two=l['alpha_to_two'],new_margin_over_two=h['alpha_to_two'])
    raise AssertionError('different removals but no divergent decision')


def run_unit(arg,source):
    (arm,seed,step),group=arg
    pairs=group.set_index(['layer','mode'])
    rows=[];traces=[]
    with ZipFile(source/'spectra.zip') as z, np.load(io.BytesIO(z.read(f'spectra/{arm}_{seed}_{step}.npz'))) as p:
        assert len(p.files)==18
        for layer in sorted(p.files):
            x=p[layer];base=None;base_trace=None
            for region,amp in CASES:
                xp=perturb(x,region,amp);f=measure(xp)
                if region=='baseline':
                    base=f
                    for mode,prefix in [('off','raw'),('strict_six','strict')]:
                        row=pairs.loc[(layer,mode)]
                        np.testing.assert_allclose([f[prefix+'_alpha'],f[prefix+'_D']],[row.alpha,row.D],rtol=1e-10)
                        assert f[prefix+'_k']==row.k_retained
                    assert f['removed']==pairs.loc[(layer,'strict_six'),'actual_removed']
                rec=dict(arm=arm,seed=seed,step=step,layer=layer,region=region,amplitude=amp,**f)
                rec.update(base_raw_k=base['raw_k'],base_strict_k=base['strict_k'],
                           base_removed=base['removed'],base_raw_alpha=base['raw_alpha'],
                           base_strict_alpha=base['strict_alpha'],delta_raw=f['raw_alpha']-base['raw_alpha'],
                           delta_strict=f['strict_alpha']-base['strict_alpha'],
                           raw_rank_changed=f['raw_k']!=base['raw_k'],
                           strict_rank_changed=f['strict_full_k']!=base['strict_full_k'],
                           removal_changed=f['removed']!=base['removed'],
                           clipping_flipped=(f['removed']>0)!=(base['removed']>0))
                rows.append(rec)
                if rec['removal_changed']:
                    if base_trace is None:base_trace=trace(x)
                    audit=first_divergence(base_trace,trace(xp))
                    traces.append(dict(arm=arm,seed=seed,step=step,layer=layer,region=region,amplitude=amp,
                                       base_removed=base['removed'],removed=f['removed'],
                                       raw_rank_changed=rec['raw_rank_changed'],**audit))
    return rows,traces


def summarize(d):
    rows=[]
    key=['arm','step','region','amplitude']
    for group,g in d.groupby(key):
        rows.append(dict(zip(key,group))|dict(n_fits=len(g),raw_cutoff_switches=g.raw_rank_changed.sum(),
                    strict_cutoff_switches=g.strict_rank_changed.sum(),changed_n_removed=g.removal_changed.sum(),
                    clipping_flips=g.clipping_flipped.sum(),median_abs_delta_raw=g.delta_raw.abs().median(),
                    median_abs_delta_strict=g.delta_strict.abs().median(),max_abs_delta_raw=g.delta_raw.abs().max(),
                    max_abs_delta_strict=g.delta_strict.abs().max(),
                    strict_crosses_2=((g.strict_alpha<2)!=(g.base_strict_alpha<2)).sum()))
    models=[]
    for group,g in d.groupby(key+['seed']):
        row=dict(zip(key+['seed'],group))
        for mode in ('raw','strict'):
            w=(g[mode+'_k']/g.N)/(g[mode+'_D']+.02)
            row[mode+'_weighted_alpha']=np.average(g[mode+'_alpha'],weights=w)
        models.append(row)
    model=pd.DataFrame(models)
    return pd.DataFrame(rows),model


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--output',type=Path,default=HERE)
    ap.add_argument('--workers',type=int,default=3)
    a=ap.parse_args()
    if version('weightwatcher')!='0.7.7':
        raise RuntimeError('Install weightwatcher==0.7.7')
    d=pd.read_csv(a.source/'layer_fits.csv')
    d=d[(d.step==20000)|((d.arm=='sgdm')&(d.step==33000))]
    assert len(d)==720
    groups=list(d.groupby(['arm','seed','step']))
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        results=list(pool.map(partial(run_unit,source=a.source),groups))
    result=pd.DataFrame([r for rows,_ in results for r in rows]);assert len(result)==len(CASES)*360
    traces=pd.DataFrame([r for _,rows in results for r in rows])
    summary,models=summarize(result)
    control=result[result.region=='scale']
    assert not control.raw_rank_changed.any() and not control.removal_changed.any() and not control.strict_rank_changed.any()
    assert max(control.delta_raw.abs().max(),control.delta_strict.abs().max())<1e-10
    a.output.mkdir(exist_ok=True,parents=True)
    for name,t in [('perturbed_fits.csv.gz',result),('clipping_switch_trace.csv',traces),
                   ('perturbation_summary.csv',summary),('model_means_by_seed.csv',models)]:
        t.to_csv(a.output/name,index=False,float_format='%.12g',
            compression={'method':'gzip','mtime':0} if name.endswith('gz') else None)
    print(len(result),'fits;',len(traces),'changed removal decisions')


if __name__=='__main__':
    main()
